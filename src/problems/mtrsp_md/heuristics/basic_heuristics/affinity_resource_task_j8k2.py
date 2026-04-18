from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def affinity_resource_task_j8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Resource-Task Affinity Heuristic (DRTA).
    
    This heuristic selects task-tugboat assignments based on a multi-dimensional 
    affinity score that balances temporal slack, spatial displacement from home bases, 
    and resource HP efficiency.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Global Statistics for Normalization
    avg_hp = sum(tug_hp) / num_tugboats
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    tug_states = []
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Task-Coalition Affinity
    best_op = None
    max_affinity = -float('inf')
    
    # Sort tasks by a mix of urgency and HP requirement to focus search
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:15]: # Look at the 15 most urgent/heavy tasks
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            # Base capacity check
            if not routes[tug['id']] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[t_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return to base check
            ret_node = num_tasks + abs(tug['b_id'])
            r_key = f"{tid}_{ret_node}"
            if r_key not in time_matrix: continue
            
            fuel_needed = (time_matrix[t_key] * tug_betas[tug['id']] * tug['hp']) + \
                          (task_durations[t_idx] * tug_alphas[tug['id']] * tug['hp']) + \
                          (time_matrix[r_key] * tug_betas[tug['id']] * tug['hp'])
            
            if tug['fuel'] + fuel_needed <= tug['fuel_cap'] and start_time + task_durations[t_idx] + time_matrix[r_key] <= horizon:
                feasible_tugs.append({
                    'id': tug['id'], 'arr': arr_time, 'start': start_time, 
                    'fuel_cons': fuel_needed, 'hp': tug['hp'], 'base': tug['b_id']
                })
        
        if not feasible_tugs: continue
        
        # Build best coalition using an efficiency-first greedy approach
        feasible_tugs.sort(key=lambda x: (x['start'], x['fuel_cons'] / x['hp']))
        
        best_coalition = None
        current_max_r = min(len(feasible_tugs), task_max_vessels[t_idx])
        
        for r in range(1, current_max_r + 1):
            # Check subsets of the top 8 most efficient tugs for this task
            for combo in combinations(feasible_tugs[:8], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return constraints for all in combo
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(c['base'])}"] > horizon for c in combo):
                    continue
                
                # Coalition Score: Efficiency + HP Preservation
                # Penalize using high-HP tugs for low-HP tasks
                hp_waste = total_hp - task_hp_req[t_idx]
                fuel_eff = sum(c['fuel_cons'] for c in combo)
                
                c_score = -(fuel_eff * 0.01) - (hp_waste * 0.05)
                
                if best_coalition is None or c_score > best_coalition['score']:
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start, 'score': c_score}

        if best_coalition:
            # 5. Global Affinity Synthesis
            # Urgency: How close are we to the deadline?
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            
            # Scarcity: How many other tugs could have done this?
            scarcity = 1.0 / (len(feasible_tugs) + 0.5)
            
            # Spatial Displacement: Does this pull tugs away from their base cluster?
            # (Simplified as a penalty for starting new routes if base is busy)
            base_load_penalty = 0.0
            for k_id in best_coalition['tugs']:
                if not routes[k_id]:
                    b_id = tug_bases[k_id]
                    base_load_penalty += (base_usage[b_id] + 1) / base_caps[abs(b_id)-1]

            # Final affinity score
            affinity = (8.0 * urgency) + (10.0 * scarcity) + (1.2 * best_coalition['score']) - (1.5 * base_load_penalty)
            
            if affinity > max_affinity:
                max_affinity = affinity
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
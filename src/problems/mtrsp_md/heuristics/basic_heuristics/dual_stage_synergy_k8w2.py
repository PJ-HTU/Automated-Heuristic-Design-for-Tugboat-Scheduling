from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def dual_stage_synergy_k8w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dual-Stage Resource Synergy Heuristic.
    
    This heuristic selects tasks based on a 'Synergy Index' that combines:
    1. Resource Efficiency: Cost per HP delivered.
    2. Temporal Fitting: Minimizing idle time while preserving future flexibility.
    3. Look-Ahead Fuel Risk: Penalizing assignments that consume a high % of remaining fuel.
    """
    
    # 1. Extract Data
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

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {abs(b_id): 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[abs(b_id)] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k],
            'beta': tug_betas[k], 'alpha': tug_alphas[k]
        })

    # 4. Evaluate Tasks
    best_op = None
    max_synergy_score = -float('inf')
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check
            if not routes[k] and base_usage[abs(tug['b_id'])] >= base_caps[abs(tug['b_id']) - 1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            f_travel = time_matrix[travel_key] * tug['beta'] * tug['hp']
            f_service = task_durations[t_idx] * tug['alpha'] * tug['hp']
            f_return = time_matrix[ret_key] * tug['beta'] * tug['hp']
            total_f_needed = f_travel + f_service + f_return
            
            if tug['fuel'] + total_f_needed > tug['fuel_cap']: continue
            
            # Efficiency metrics
            idle_time = start_time - tug['time']
            fuel_efficiency = f_service / (f_travel + 1.0) # Ratio of useful work to travel
            
            feasible_tugs.append({
                'id': k, 'arr': arr_time, 'start': start_time, 
                'fuel_needed': f_travel + f_service, 
                'efficiency': fuel_efficiency, 'idle': idle_time
            })

        if not feasible_tugs: continue

        # Sort tugs by a blend of earliest availability and fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['start'], -x['efficiency']))
        
        # Find optimal coalition
        best_coalition = None
        best_c_score = -float('inf')
        
        max_v = min(len(feasible_tugs), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Use a greedy subset of the best ranked tugs
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 6)], r):
                total_hp = sum(tug_states[c['id']]['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return horizon for all members
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks + abs(tug_states[c['id']]['b_id'])}"] > horizon for c in combo):
                    continue

                # Coalition Synergy Score
                avg_idle = sum(c['idle'] for c in combo) / r
                total_fuel = sum(c['fuel_needed'] for c in combo)
                hp_waste = total_hp - task_hp_req[t_idx]
                
                # We want: Low idle, low fuel, low HP waste
                c_score = -(avg_idle * 1.5) - (total_fuel * 0.002) - (hp_waste * 0.01)
                
                if c_score > best_c_score:
                    best_c_score = c_score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}

        if best_coalition:
            # Task Priority Score
            # 1. Urgency: How close to the end of the time window?
            urgency = (task_tw_upper[t_idx] - best_coalition['start']) / (horizon + 1)
            # 2. Scarcity: How many tugs can actually reach this task?
            scarcity = 1.0 / (len(feasible_tugs) + 0.5)
            # 3. Base Balance: Avoid depleting a single base
            base_impact = 0.0
            for k_id in best_coalition['tugs']:
                if not routes[k_id]:
                    b_idx = abs(tug_states[k_id]['b_id'])
                    base_impact += (base_usage[b_idx] / base_caps[b_idx - 1])

            # Global score synthesis
            total_score = (10.0 * scarcity) - (5.0 * urgency) + best_c_score - (3.0 * base_impact)
            
            if total_score > max_synergy_score:
                max_synergy_score = total_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def bottleneck_aware_coalition_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Resource-Bottleneck-Aware Coalition (RBAC) - Version v4k2
    
    This heuristic focuses on identifying tasks that are likely to become bottlenecks due to 
    high horsepower requirements or limited temporal windows, while managing tugboat 
    base capacities to maintain global flexibility.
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

    # 3. Assess Tugboat and Base States
    tug_states = []
    base_counts = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_counts[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 
            'fuel_rem': tug_fuel_cap[k] - c_fuel, 
            'b_id': b_id, 'hp': tug_hp[k],
            'is_active': len(routes[k]) > 0
        })

    # 4. Task Competition Analysis (Bottleneck Detection)
    # Calculate how many uncompleted tasks overlap with each task's window
    task_competition = {}
    for t1 in uncompleted:
        comp_count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check for temporal overlap
            if not (task_tw_upper[t1-1] < task_tw_lower[t2-1] or task_tw_lower[t1-1] > task_tw_upper[t2-1]):
                comp_count += 1
        task_competition[t1] = comp_count

    # 5. Evaluate Proposals
    best_op = None
    best_bottleneck_score = -float('inf')
    
    # Sort uncompleted by a combination of urgency and competition
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_competition[x]))
    candidates = uncompleted[:min(15, len(uncompleted))]

    for tid in candidates:
        t_idx = tid - 1
        req_hp = task_hp_req[t_idx]
        
        # Determine feasible tugboats for this specific task
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            # Base capacity constraint
            if not tug['is_active'] and base_counts[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            move_key = f"{tug['node']}_{tid}"
            if move_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[move_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            end_time = start_time + task_durations[t_idx]
            if end_time + time_matrix[ret_key] > horizon: continue
            
            # Fuel check
            move_fuel = time_matrix[move_key] * tug_betas[k] * tug['hp']
            serv_fuel = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            ret_fuel = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if move_fuel + serv_fuel + ret_fuel > tug['fuel_rem']: continue
            
            # Efficiency metrics for this tug
            # We prefer tugs that are already out (is_active) or have low HP overhead
            tug_score = (10.0 if tug['is_active'] else 0.0) - (move_fuel / 100.0)
            feasible_tugs.append({'id': k, 'arr': arr_time, 'score': tug_score, 'hp': tug['hp'], 'cost': move_fuel + serv_fuel})

        if not feasible_tugs:
            continue

        # Sort feasible tugs by their individual suitability
        feasible_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        # Coalition Building (Search for minimal cost/HP waste)
        best_task_coalition = None
        min_waste = float('inf')
        
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            # Use a greedy approach for the coalition to handle larger r
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 10)], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < req_hp: continue
                
                # Check simultaneous arrival
                actual_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if actual_start > task_tw_upper[t_idx]: continue
                
                # Calculate HP waste (don't over-allocate large tugs to small tasks)
                waste = total_hp - req_hp
                if waste < min_waste:
                    min_waste = waste
                    best_task_coalition = {
                        'tugs': [c['id'] for c in combo],
                        'start': actual_start,
                        'cost': sum(c['cost'] for c in combo)
                    }

        if best_task_coalition:
            # Final Scoring: Combine Task Priority and Coalition Quality
            # Urgency: (Horizon - Latest Start) / Horizon
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # Competition: Normalized by number of uncompleted tasks
            comp_factor = task_competition[tid] / (len(uncompleted) + 1)
            # HP Efficiency: 1.0 is perfect, lower is worse
            hp_efficiency = req_hp / (sum(tug_hp[k] for k in best_task_coalition['tugs']))
            
            # Global Score logic:
            # High priority on tasks that are both urgent and highly competed for.
            # Penalty for excessive fuel and HP waste.
            score = (8.0 * urgency) + (5.0 * comp_factor) + (2.0 * hp_efficiency) - (best_task_coalition['cost'] / 5000.0)
            
            if score > best_bottleneck_score:
                best_bottleneck_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_task_coalition['tugs'],
                    task_id=tid,
                    start_time=best_task_coalition['start']
                )

    return best_op, {}
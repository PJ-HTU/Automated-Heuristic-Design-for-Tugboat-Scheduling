from src.problems.mtrsp_md.components import Solution, AppendTaskOperator
import math
from itertools import combinations

def bottleneck_aware_feasible_v2_f8d2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Bottleneck-Aware Heuristic with Strict Feasibility (STBA-SF).
    
    Fixes:
    1. Robust fuel tracking (Current -> Task -> Base).
    2. Dynamic Base Capacity tracking.
    3. Precise Time-Window and Planning Horizon validation.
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

    # 3. Assess Tugboat States and Current Base Load
    # Base indexing in input is -1, -2... base_capacity is 0-indexed.
    # Base b (negative) corresponds to base_caps[abs(b)-1]
    base_usage = {b_idx: 0 for b_idx in range(-1, -len(base_caps) - 1, -1)}
    tug_states = []
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                move_key = f"{prev}_{tid}"
                c_fuel += time_matrix.get(move_key, 0.0) * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'home_base': home_base, 'hp': tug_hp[k]
        })

    # 4. Reachability Analysis (Bottleneck Detection)
    reachability_map = {}
    for tid in uncompleted:
        reach_count = 0
        t_idx = tid - 1
        for tug in tug_states:
            # Check base capacity if tug is not yet used
            if not routes[tug['id']] and base_usage[tug['home_base']] >= base_caps[abs(tug['home_base'])-1]:
                continue
            
            t_key = f"{tug['node']}_{tid}"
            dest_node = num_tasks + abs(tug['home_base'])
            ret_key = f"{tid}_{dest_node}"
            
            if t_key in time_matrix and ret_key in time_matrix:
                arr = tug['time'] + time_matrix[t_key]
                if arr <= task_tw_upper[t_idx]:
                    reach_count += 1
        reachability_map[tid] = reach_count

    # 5. Candidate Evaluation
    best_op = None
    best_global_score = -float('inf')
    
    # Sort tasks: fewer reachable tugboats first, then earlier deadline
    uncompleted.sort(key=lambda x: (reachability_map[x], task_tw_upper[x-1]))
    
    for tid in uncompleted[:15]: # Search space limit
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Check
            if not routes[k] and base_usage[tug['home_base']] >= base_caps[abs(tug['home_base'])-1]:
                continue
            
            # Time and Path Check
            t_key = f"{tug['node']}_{tid}"
            dest_node = num_tasks + abs(tug['home_base'])
            ret_key = f"{tid}_{dest_node}"
            
            if t_key not in time_matrix or ret_key not in time_matrix:
                continue
            
            arr_time = tug['time'] + time_matrix[t_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            finish_time = start_time + task_durations[t_idx]
            
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            if finish_time + time_matrix[ret_key] > horizon + 1e-6: continue
            
            # Fuel Check (Crucial: Must include return journey to base)
            f_travel = time_matrix[t_key] * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_return = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k] + 1e-6:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time,
                'cost': f_travel + f_service,
                'efficiency': (f_travel + f_service) / tug_hp[k]
            })

        if not feasible_tugs: continue

        # Coalition Building
        feasible_tugs.sort(key=lambda x: x['efficiency'])
        
        best_coalition = None
        best_coalition_cost = float('inf')
        
        # Try different coalition sizes
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            # Greedy subset of best efficiency tugs for this task
            combo = feasible_tugs[:r]
            if sum(c['hp'] for c in combo) >= task_hp_req[t_idx]:
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start <= task_tw_upper[t_idx]:
                    total_c = sum(c['cost'] for c in combo)
                    if total_c < best_coalition_cost:
                        best_coalition_cost = total_c
                        best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}
                    break # Found smallest efficient coalition

        if best_coalition:
            # Scoring logic: Priority to bottlenecks and urgency
            reach_score = 100.0 / (reachability_map[tid] + 0.1)
            urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
            efficiency_penalty = best_coalition_cost * 0.001
            
            global_score = reach_score + (10.0 * urgency_score) - efficiency_penalty
            
            if global_score > best_global_score:
                best_global_score = global_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
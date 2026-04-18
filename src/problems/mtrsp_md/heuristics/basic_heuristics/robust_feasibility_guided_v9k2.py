from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_feasibility_guided_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Feasibility-Guided Heuristic (RFGH).
    Focuses on strict constraint validation for Multi-Base Tugboat Routing.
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

    # 3. Pre-calculate Tugboat Status and Base Load accurately
    tug_states = []
    # Base indices are -1, -2, ... -num_bases. 
    # Map them to 0-indexed for base_caps access: abs(b_id) - 1
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        used_fuel = 0.0
        current_time = 0.0
        current_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                used_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                used_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                current_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            current_node = prev_node
            
        tug_states.append({
            'id': k, 'node': current_node, 'time': current_time, 
            'fuel_used_so_far': used_fuel, 'b_id': b_id
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (tightest upper window first)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))

    for tid in uncompleted[:15]: # Limit search breadth for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['b_id']
            
            # C7: Base Capacity Check (only if tugboat is starting its first task)
            if not routes[k]:
                if base_usage[b_id] >= base_caps[abs(b_id)-1]:
                    continue
            
            # C12/C13: Time Propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Time Window
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # C11: Planning Horizon & Return Path
            # Node Encoding: Base b has destination node n - b
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            end_time = start_time + task_durations[t_idx]
            if end_time + time_matrix[ret_key] > horizon + 1e-6: continue
            
            # C14: Fuel Capacity Check (Full Route simulation)
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_return = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            total_fuel = tug['fuel_used_so_far'] + f_travel + f_service + f_return
            if total_fuel > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'fuel_inc': f_travel + f_service, 'start': start_time
            })

        if not feasible_tugs: continue

        # Check if task requirements can be met (C1, C2)
        feasible_tugs.sort(key=lambda x: x['arr'])
        
        # Try to find a valid coalition
        best_coalition = None
        # Greedy coalition building to satisfy HP requirement
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:8], r): # Top 8 tugs by arrival
                total_hp = sum(c['hp'] for c in combo)
                if total_hp >= task_hp_req[t_idx]:
                    sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    if sync_start <= task_tw_upper[t_idx]:
                        total_fuel_inc = sum(c['fuel_inc'] for c in combo)
                        # Heuristic score: Higher is better
                        # Prioritize: 1. Smallest sync_start, 2. Lower fuel consumption
                        score = (horizon - sync_start) * 2.0 - (total_fuel_inc / 1000.0)
                        
                        if score > max_score:
                            max_score = score
                            best_coalition = ([c['id'] for c in combo], sync_start)
                            break
            if best_coalition: break

        if best_coalition:
            best_op = AppendTaskOperator(
                tugboat_ids=best_coalition[0],
                task_id=tid,
                start_time=best_coalition[1]
            )

    return best_op, {}
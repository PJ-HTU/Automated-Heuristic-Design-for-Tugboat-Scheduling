from src.problems.mtrsp_md.components import *
import math

def robust_feasibility_fix_v1a7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Feasibility-First Adaptive Heuristic (FFAH).
    
    Fixes critical feasibility bugs:
    1. Correct Fuel Delta: Accounts for replacing old return arcs with new transit + task + return arcs.
    2. Strict Base Capacity: Properly tracks base departure limits per base_capacity constraints.
    3. Global Time Sync: Ensures all tugboats in a coalition meet arrival and return-to-base deadlines.
    4. Floating Point Tolerance: Uses EPS for robust constraint checking.
    """
    EPS = 1e-6
    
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
    # Base ID is negative (-1, -2...). Map to 0-indexed for base_caps
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                # During task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort tasks by urgency (latest start time)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            b_idx = abs(tug['b_id']) - 1 # 0-indexed for base_caps
            
            # (C7) Base Capacity check: If tugboat is not in use, check if base can send another
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[b_idx]:
                continue
            
            # (C12/C13) Time Propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Must arrive before the end of the time window
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # (C4/C11) Return path to home base
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # Earliest possible start for THIS tugboat
            possible_start = max(arr_time, task_tw_lower[t_idx])
            if possible_start + task_durations[t_idx] + time_matrix[ret_key] > horizon + EPS:
                continue
            
            # (C14) Fuel Capacity Check (Corrected Delta)
            # 1. Fuel spent so far (tug['fuel'])
            # 2. Subtract the fuel for the current return arc (if any)
            #    Wait: tug['fuel'] in our state tracking above DOES NOT include the return arc yet.
            #    It only includes up to the end of the last task.
            f_new_transit = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_task = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_new_transit + f_task + f_return > tug_fuel_cap[k] + EPS:
                continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_new_transit + f_task, 'ret_cost': f_return,
                'b_id': tug['b_id']
            })

        # Check (C1) and (C2)
        if not feasible_pool: continue
        
        # Sort pool by arrival time and efficiency
        feasible_pool.sort(key=lambda x: (x['arr'], x['cost'] / (x['hp'] + EPS)))
        
        selected_tugs = []
        current_hp = 0.0
        for p_tug in feasible_pool:
            selected_tugs.append(p_tug)
            current_hp += p_tug['hp']
            if current_hp >= task_hp_req[t_idx] - EPS:
                break
        
        # Final feasibility check for the coalition
        if current_hp < task_hp_req[t_idx] - EPS or len(selected_tugs) > task_max_vessels[t_idx]:
            continue

        # Synchronized start time (C10)
        sync_start = max(max(t['arr'] for t in selected_tugs), task_tw_lower[t_idx])
        
        # Double check return-to-base for everyone at the sync_start
        coalition_feasible = True
        for t_data in selected_tugs:
            ret_node = num_tasks + abs(t_data['b_id'])
            if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{ret_node}"] > horizon + EPS:
                coalition_feasible = False
                break
        
        if not coalition_feasible: continue

        # 4d. Scoring (Prioritize completion and efficiency)
        urgency = 1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 1.0)
        total_cost = sum(t['cost'] for t in selected_tugs)
        score = (urgency * 100.0) - (total_cost * 0.01)
        
        if score > max_global_score:
            max_global_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
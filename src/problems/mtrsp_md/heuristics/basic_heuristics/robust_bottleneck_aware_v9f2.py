from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck and Resource-Aware Heuristic (RBRA).
    Fixes feasibility by:
    1. Mandatory Return-to-Base fuel and time validation.
    2. Atomic base capacity checking.
    3. Strict coalition synchronization for collaborative tasks.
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

    # 3. Calculate Current Tugboat States (Robustly)
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Service task
                t_start = task_start_times[tid]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = t_start + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Find Feasible Candidates with Look-Ahead
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Check: If tugboat is starting its first task, check base limits
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # 1. Travel to Task Node
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            t_to_task = time_matrix[travel_key]
            
            # 2. Time Window Check
            arr_time = tug['time'] + t_to_task
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # 3. Mandatory Return-to-Base Check (The "Look-Ahead")
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            t_return = time_matrix[ret_key]
            
            finish_time = start_time + task_durations[t_idx]
            if finish_time + t_return > horizon + 1e-6: continue
            
            # 4. Total Fuel Consumption (Travel + Service + Return)
            f_to_task = t_to_task * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = t_return * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_to_task + f_service + f_return > tug_fuel_cap[k] + 1e-6:
                continue
            
            feasible_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': t_to_task, 'b_id': tug['b_id']
            })
        
        if feasible_for_task:
            task_candidates.append((tid, feasible_for_task))

    if not task_candidates:
        return None, {}

    # Sort tasks by Scarcity (fewest feasible tugs) and Urgency
    task_candidates.sort(key=lambda x: (len(x[1]), task_tw_upper[x[0]-1]))

    best_op = None
    max_score = -float('inf')
    
    for tid, feasible_tugs in task_candidates[:15]:
        t_idx = tid - 1
        # Sort tugs by HP efficiency (use smallest possible) then proximity
        feasible_tugs.sort(key=lambda x: (x['hp'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        temp_base_usage = base_usage.copy()
        
        for ft in feasible_tugs:
            # Check if adding this tug violates base capacity (if it's the tug's first task)
            k_id = ft['id']
            if not routes[k_id]:
                if temp_base_usage[ft['b_id']] >= base_caps[abs(ft['b_id'])-1]:
                    continue
            
            selected_tugs.append(ft)
            if not routes[k_id]:
                temp_base_usage[ft['b_id']] += 1
                
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # Final validation of coalition
        if current_hp < task_hp_req[t_idx] - 1e-6 or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring
        scarcity = 50.0 / (len(feasible_tugs) + 1)
        hp_efficiency = -5.0 * (current_hp / task_hp_req[t_idx])
        urgency = 10.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        score = scarcity + hp_efficiency + urgency
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
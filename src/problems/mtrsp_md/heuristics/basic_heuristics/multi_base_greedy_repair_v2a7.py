import math

def multi_base_greedy_repair_v2a7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Greedy Insertion heuristic with comprehensive feasibility checks 
    for Multi-Base Tugboat Routing (MTRSP-MB).
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]

    if not uncompleted_tasks:
        return AppendTaskOperator([], 0, 0.0), algorithm_data

    # 2. Pre-calculate current base usage (Constraint C7/C8)
    base_usage = {} # base_index (negative) -> count
    for k_idx, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b = tug_base[k_idx]
            base_usage[b] = base_usage.get(b, 0) + 1

    # 3. Try to insert uncompleted tasks
    # We sort tasks by earliest start time to respect temporal flow
    uncompleted_tasks.sort(key=lambda x: task_tw_lower[x-1])

    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id - 1]
        max_tugs = task_max_tugs[task_id - 1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            b_origin = tug_base[k]
            b_dest = num_tasks - b_origin
            route = current_sol.routes[k]
            
            # Base Capacity Check: If tugboat is starting a new route, check base limit
            if not route:
                if base_usage.get(b_origin, 0) >= base_cap[abs(b_origin) - 1]:
                    continue
            
            # Time & Path Calculation
            if not route:
                prev_node = b_origin
                ready_time = 0.0
                consumed_fuel = 0.0
            else:
                prev_node = route[-1]
                # Calculate current route fuel consumption
                # This is a simplification; in a more complex heuristic we'd cache this
                consumed_fuel = 0.0
                curr_node = b_origin
                curr_time = 0.0
                for node in route:
                    travel_key = f"{curr_node}_{node}"
                    consumed_fuel += time_matrix[travel_key] * beta[k] * tug_hp[k] # Travel to task
                    consumed_fuel += task_duration[node-1] * alpha[k] * tug_hp[k] # Service
                    curr_node = node
                ready_time = current_sol.task_start_times[prev_node] + task_duration[prev_node - 1]

            # Feasibility: Travel to task
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = ready_time + time_matrix[travel_key]
            start_time = max(arrival_at_task, task_tw_lower[task_id - 1])
            
            # Feasibility: Time Window & Planning Horizon
            if start_time > task_tw_upper[task_id - 1]: continue
            
            # Feasibility: Return to Base
            return_key = f"{task_id}_{b_dest}"
            if return_key not in time_matrix: continue
            finish_time = start_time + task_duration[task_id - 1]
            if finish_time + time_matrix[return_key] > planning_horizon: continue
            
            # Feasibility: Fuel Capacity
            added_fuel = (time_matrix[travel_key] * beta[k] * tug_hp[k]) + \
                         (task_duration[task_id - 1] * alpha[k] * tug_hp[k]) + \
                         (time_matrix[return_key] * beta[k] * tug_hp[k])
            # Note: we subtract the previous "return to base" fuel if the route wasn't empty
            if route:
                old_return_key = f"{prev_node}_{b_dest}"
                consumed_fuel -= (time_matrix[old_return_key] * beta[k] * tug_hp[k])
            
            if consumed_fuel + added_fuel <= fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tug_hp[k],
                    'travel_time': time_matrix[travel_key]
                })

        # Collaborative Check: Can we satisfy the HP requirement?
        if not candidates: continue
        
        # Sort candidates by those who can arrive earliest
        candidates.sort(key=lambda x: x['start_time'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= req_hp:
                # Re-verify latest_start (collaboration requires all to start at the same time)
                # Ensure latest_start still fits in the task's window
                if latest_start <= task_tw_upper[task_id - 1]:
                    # Check if return-to-base is still valid for all at this new start time
                    valid_all = True
                    for t_id in selected_tugs:
                        b_dest = num_tasks - tug_base[t_id]
                        if latest_start + task_duration[task_id-1] + time_matrix[f"{task_id}_{b_dest}"] > planning_horizon:
                            valid_all = False
                            break
                    
                    if valid_all and len(selected_tugs) <= max_tugs:
                        return AppendTaskOperator(selected_tugs, task_id, latest_start), algorithm_data
                break
                
    # Fallback: No feasible task addition found
    return AppendTaskOperator([], 0, 0.0), algorithm_data
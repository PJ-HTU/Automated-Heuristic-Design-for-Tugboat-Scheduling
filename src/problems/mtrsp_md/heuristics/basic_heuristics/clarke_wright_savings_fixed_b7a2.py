def clarke_wright_savings_fixed_b7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-Wright Savings heuristic for MTRSP-MB with strict feasibility checks.
    Fixes fuel capacity, base capacity, and time window propagation issues.
    """
    import math

    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_min_hp = problem_state['task_min_horsepower']
    task_service_time = problem_state['task_service_time']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    base_capacities = problem_state['base_capacity']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Track Base Usage (C7 & C8)
    # Count tugboats that have already started a route
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    for tug_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_id = tug_base_map[tug_id]
            base_usage[base_id] += 1

    # 3. Calculate Savings S_ij = T(Base, i) + T(j, Base_End) - T(i, j)
    # Only consider tasks that can be performed by at least one available tugboat
    all_savings = []
    for b_idx in range(1, num_bases + 1):
        base_id = -b_idx
        dest_node = num_tasks + b_idx
        
        for i in uncompleted_tasks:
            for j in uncompleted_tasks:
                if i == j: continue
                
                key_start = f"{base_id}_{i}"
                key_mid = f"{i}_{j}"
                key_end = f"{j}_{dest_node}"
                
                if all(k in time_matrix for k in [key_start, key_mid, key_end]):
                    savings_val = time_matrix[key_start] + time_matrix[key_end] - time_matrix[key_mid]
                    if savings_val > 0:
                        all_savings.append((savings_val, i, j, base_id, dest_node))

    all_savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to apply the best feasible saving
    for _, task_i, task_j, base_id, dest_node in all_savings:
        # Check base capacity
        if base_usage[base_id] >= base_capacities[abs(base_id)-1]:
            continue

        # Find a tugboat at this base that is currently idle
        for tug_id in range(num_tugboats):
            if tug_base_map[tug_id] != base_id or len(current_sol.routes[tug_id]) > 0:
                continue
            
            # HP Check (Ensure tugboat can solo the tasks for this heuristic step)
            if tug_hp[tug_id] < max(task_min_hp[task_i-1], task_min_hp[task_j-1]):
                continue

            # Time Propagation & Window Check
            t_base_i = time_matrix[f"{base_id}_{task_i}"]
            start_i = max(task_tw_lower[task_i-1], t_base_i)
            if start_i > task_tw_upper[task_i-1]: continue
            
            finish_i = start_i + task_service_time[task_i-1]
            t_i_j = time_matrix[f"{task_i}_{task_j}"]
            start_j = max(task_tw_lower[task_j-1], finish_i + t_i_j)
            if start_j > task_tw_upper[task_j-1]: continue
            
            finish_j = start_j + task_service_time[task_j-1]
            t_j_base = time_matrix[f"{task_j}_{dest_node}"]
            if finish_j + t_j_base > planning_horizon: continue

            # Fuel Constraint Check (C14)
            # Fuel = (Transit_Time * beta + Service_Time * alpha) * HP
            transit_time = t_base_i + t_i_j + t_j_base
            service_time = task_service_time[task_i-1] + task_service_time[task_j-1]
            total_fuel = (transit_time * tug_beta[tug_id] + service_time * tug_alpha[tug_id]) * tug_hp[tug_id]
            
            if total_fuel <= tug_fuel_cap[tug_id]:
                # Feasible! Return operator for the first task and cache the second
                algorithm_data['cw_pending_task'] = (tug_id, task_j, start_j)
                return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_i, start_time=start_i), algorithm_data

    # 5. Fallback: Single Task Insertion (Strictly Validated)
    for task_id in uncompleted_tasks:
        for tug_id in range(num_tugboats):
            base_id = tug_base_map[tug_id]
            dest_node = num_tasks + abs(base_id)
            
            if len(current_sol.routes[tug_id]) == 0 and base_usage[base_id] < base_capacities[abs(base_id)-1]:
                if tug_hp[tug_id] < task_min_hp[task_id-1]: continue
                
                t_base_task = time_matrix.get(f"{base_id}_{task_id}")
                t_task_base = time_matrix.get(f"{task_id}_{dest_node}")
                
                if t_base_task is not None and t_task_base is not None:
                    start_time = max(t_base_task, task_tw_lower[task_id-1])
                    finish_time = start_time + task_service_time[task_id-1]
                    
                    if start_time <= task_tw_upper[task_id-1] and finish_time + t_task_base <= planning_horizon:
                        fuel = ( (t_base_task + t_task_base) * tug_beta[tug_id] + task_service_time[task_id-1] * tug_alpha[tug_id] ) * tug_hp[tug_id]
                        if fuel <= tug_fuel_cap[tug_id]:
                            return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
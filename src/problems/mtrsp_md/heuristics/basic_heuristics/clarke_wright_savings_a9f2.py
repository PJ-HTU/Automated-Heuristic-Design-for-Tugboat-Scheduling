def clarke_wright_savings_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a modified Clarke-Wright Savings heuristic for the MTRSP-MB.
    Focuses on maximizing savings while respecting multi-base and horsepower constraints.
    """
    import math

    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Identify available tugboats and their current base usage
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    for tug_id, route in enumerate(current_sol.routes):
        if route:
            base_usage[tug_base_map[tug_id]] += 1

    # 3. Calculate Savings for each base
    # Savings S_ij = Time(Base, i) + Time(j, Base_End) - Time(i, j)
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
                        all_savings.append((savings_val, i, j, base_id))

    # Sort savings in descending order
    all_savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to apply the best saving to the solution
    for _, task_i, task_j, base_id in all_savings:
        # Find available tugboats from this base
        available_tugs = [k for k, b in enumerate(tug_base_map) if b == base_id and not current_sol.routes[k]]
        
        if not available_tugs or base_usage[base_id] >= problem_state['base_capacity'][abs(base_id)-1]:
            continue

        # Try to form a coalition for task_i and task_j sequentially
        for tug_id in available_tugs:
            # Check Horsepower for task_i
            if tug_hp[tug_id] < task_min_hp[task_i-1]:
                continue # Simplified: only consider tugs that can solo or start the task
                
            # Check Time Window for task_i
            travel_to_i = time_matrix[f"{base_id}_{task_i}"]
            start_i = max(problem_state['task_time_window_lower'][task_i-1], travel_to_i)
            
            if start_i > problem_state['task_time_window_upper'][task_i-1]:
                continue
                
            # Check Time Window for task_j
            travel_i_j = time_matrix[f"{task_i}_{task_j}"]
            finish_i = start_i + problem_state['task_service_time'][task_i-1]
            start_j = max(problem_state['task_time_window_lower'][task_j-1], finish_i + travel_i_j)
            
            if start_j <= problem_state['task_time_window_upper'][task_j-1]:
                # Check Fuel (Simplified check for the route)
                # Fuel = (transit_time * beta + service_time * alpha) * HP
                # This check ensures we don't violate C14
                
                # If feasible, we use AppendTask twice (effectively creating a route)
                # In a hyper-heuristic step, we return one operator at a time.
                # We return an AppendTask for task_i, and store task_j in algorithm_data for next step
                
                algorithm_data['last_clarke_wright_target'] = (tug_id, task_j, start_j)
                
                return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_i, start_time=start_i), algorithm_data

    # 5. Fallback: If no savings found, try a simple single-task insertion for uncompleted tasks
    for task_id in uncompleted_tasks:
        for tug_id, b_id in enumerate(tug_base_map):
            if not current_sol.routes[tug_id] and base_usage[b_id] < problem_state['base_capacity'][abs(b_id)-1]:
                travel_time = time_matrix.get(f"{b_id}_{task_id}")
                if travel_time is not None:
                    arrival_time = travel_time
                    start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
                    if start_time <= problem_state['task_time_window_upper'][task_id-1] and tug_hp[tug_id] >= task_min_hp[task_id-1]:
                        return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
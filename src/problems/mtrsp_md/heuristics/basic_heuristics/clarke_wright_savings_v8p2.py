def clarke_wright_savings_v8p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings-based heuristic adapted for Multi-Base Tugboat Routing.
    Strategy: Unexplored Clarke-Wright Savings.
    """
    import math

    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks or tasks needing more horsepower
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    # 3. Calculate Savings Matrix for each base
    # Savings S_ij = (Base_b -> i -> Base_b) + (Base_b -> j -> Base_b) - (Base_b -> i -> j -> Base_b)
    # Simplified for transit time: S_ij = Time(i, Base_dest) + Time(Base_orig, j) - Time(i, j)
    savings = []
    for b_idx in range(1, num_bases + 1):
        base_orig = -b_idx
        base_dest = num_tasks + b_idx
        for i in range(1, num_tasks + 1):
            for j in range(1, num_tasks + 1):
                if i == j: continue
                
                key_i_dest = f"{i}_{base_dest}"
                key_orig_j = f"{base_orig}_{j}"
                key_i_j = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_i_dest, key_orig_j, key_i_j]):
                    s_val = time_matrix[key_i_dest] + time_matrix[key_orig_j] - time_matrix[key_i_j]
                    if s_val > 0:
                        savings.append((s_val, i, j, b_idx))
    
    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Strategy: Try to insert an uncompleted task using the best saving link
    for _, task_i, task_j, base_idx in savings:
        target_task = None
        if task_i in uncompleted_tasks: target_task = task_i
        elif task_j in uncompleted_tasks: target_task = task_j
        
        if not target_task: continue

        # Find a tugboat from the required base
        eligible_tugs = [k for k, b in enumerate(tug_base_map) if b == -base_idx]
        
        for tug_id in eligible_tugs:
            route = current_sol.routes[tug_id]
            
            # Try appending the target_task to the end of the route
            # Calculate arrival time
            prev_node = route[-1] if route else -base_idx
            travel_key = f"{prev_node}_{target_task}"
            
            if travel_key not in time_matrix: continue
            
            arrival_time = 0
            if not route:
                arrival_time = time_matrix[travel_key]
            else:
                prev_start = current_sol.task_start_times[prev_node]
                arrival_time = prev_start + problem_state['task_service_time'][prev_node-1] + time_matrix[travel_key]
            
            # Check time window
            start_time = max(arrival_time, problem_state['task_time_window_lower'][target_task-1])
            if start_time <= problem_state['task_time_window_upper'][target_task-1]:
                
                # Check fuel (simplified check for the operator stage)
                # The validation_solution helper is usually called post-operator, 
                # but here we generate the operator.
                
                # Check Horsepower if we add this tugboat
                current_hps = sum(tug_hp[tid] for tid in current_sol.task_tugboats.get(target_task, []))
                if current_hps + tug_hp[tug_id] <= problem_state['task_max_tugs'][target_task-1] * max(tug_hp): # Heuristic bound
                    
                    # Return Append Operator
                    return AppendTaskOperator(tugboat_ids=tug_id, task_id=target_task, start_time=start_time), algorithm_data

    # 5. Fallback: If no savings-based merge found, try standard base-to-task assignment for uncompleted
    for task_id in uncompleted_tasks:
        for b_idx in range(1, num_bases + 1):
            base_orig = -b_idx
            key = f"{base_orig}_{task_id}"
            if key in time_matrix:
                arrival = time_matrix[key]
                start = max(arrival, problem_state['task_time_window_lower'][task_id-1])
                if start <= problem_state['task_time_window_upper'][task_id-1]:
                    eligible_tugs = [k for k, b in enumerate(tug_base_map) if b == -b_idx]
                    for tid in eligible_tugs:
                        if not current_sol.routes[tid]: # Use idle tugs first
                            return AppendTaskOperator(tugboat_ids=tid, task_id=task_id, start_time=start), algorithm_data

    # If no move found, return dummy data
    return None, algorithm_data
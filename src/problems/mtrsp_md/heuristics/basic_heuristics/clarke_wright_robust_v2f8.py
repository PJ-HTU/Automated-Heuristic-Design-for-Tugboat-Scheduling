def clarke_wright_robust_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Multi-Base Clarke-Wright Savings heuristic with rigorous feasibility checks.
    Ensures fuel, base capacity, time windows, and return-to-base constraints are met.
    """
    import math

    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    task_min_hp = problem_state['task_min_horsepower']
    tugboat_hp = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Check Base Capacity (C7)
    # Count how many tugboats have already departed from each base
    base_usage = {} # base_idx -> count
    for k in range(num_tugboats):
        if current_sol.routes[k]:
            b = tugboat_base_assignment[k]
            base_usage[b] = base_usage.get(b, 0) + 1

    def is_feasible(tug_k, route_extension, new_start_times):
        """Checks if adding the extension to tug_k is feasible for all constraints."""
        b_idx = tugboat_base_assignment[tug_k]
        dest_node = num_tasks + abs(b_idx)
        
        # Base Capacity Check (only if tugboat was empty)
        if not current_sol.routes[tug_k]:
            if base_usage.get(b_idx, 0) >= base_cap[abs(b_idx)-1]:
                return False, 0
        
        # Build the full hypothetical route
        full_route = current_sol.routes[tug_k] + route_extension
        curr_time = 0
        curr_fuel = 0
        prev_node = b_idx
        
        for task_id in full_route:
            # Travel to task
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: return False, 0
            t_travel = time_matrix[travel_key]
            
            arrival_time = curr_time + t_travel
            start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
            
            # Time Window (C10)
            if start_time > problem_state['task_time_window_upper'][task_id-1]: return False, 0
            
            # Duration and Horizon (C11)
            duration = problem_state['task_service_time'][task_id-1]
            if start_time + duration > horizon: return False, 0
            
            # Fuel (C14)
            # Travel fuel: beta * HP * time
            curr_fuel += beta[tug_k] * tugboat_hp[tug_k] * t_travel
            # Service fuel: alpha * HP * duration
            curr_fuel += alpha[tug_k] * tugboat_hp[tug_k] * duration
            
            curr_time = start_time + duration
            prev_node = task_id # Exit location of task
            
        # Return to base check
        back_key = f"{prev_node}_{dest_node}"
        if back_key not in time_matrix: return False, 0
        t_back = time_matrix[back_key]
        curr_fuel += beta[tug_k] * tugboat_hp[tug_k] * t_back
        
        if curr_time + t_back > horizon: return False, 0
        if curr_fuel > fuel_cap[tug_k]: return False, 0
        
        return True, new_start_times.get(route_extension[0], 0)

    # 3. Savings Calculation
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            # Only suggest pairs that meet individual HP requirements
            for k in range(num_tugboats):
                if tugboat_hp[k] < task_min_hp[i-1] or tugboat_hp[k] < task_min_hp[j-1]:
                    continue
                
                b_idx = tugboat_base_assignment[k]
                dest_node = num_tasks + abs(b_idx)
                
                t_bi = time_matrix.get(f"{b_idx}_{i}", 1e6)
                t_id = time_matrix.get(f"{i}_{dest_node}", 1e6)
                t_bj = time_matrix.get(f"{b_idx}_{j}", 1e6)
                t_jd = time_matrix.get(f"{j}_{dest_node}", 1e6)
                t_ij = time_matrix.get(f"{i}_{j}", 1e6)
                
                if any(t > horizon for t in [t_bi, t_id, t_bj, t_jd, t_ij]): continue
                
                s_val = t_id + t_bj - t_ij
                if s_val > 0:
                    savings.append(((i, j), k, s_val))

    savings.sort(key=lambda x: x[2], reverse=True)

    # 4. Try best saving
    for (task_i, task_j), tug_k, _ in savings:
        # Check if tug_k is available (for simplicity in this operator, we use idle tugs)
        if not current_sol.routes[tug_k]:
            b_idx = tugboat_base_assignment[tug_k]
            t_bi = time_matrix.get(f"{b_idx}_{task_i}", 0)
            start_i = max(t_bi, problem_state['task_time_window_lower'][task_i-1])
            
            valid, st = is_feasible(tug_k, [task_i], {task_i: start_i})
            if valid:
                return AppendTaskOperator(tugboat_ids=tug_k, task_id=task_i, start_time=st), algorithm_data

    # 5. Fallback: Simple Feasible Assignment
    for task_id in uncompleted_tasks:
        for tug_k in range(num_tugboats):
            if tugboat_hp[tug_k] >= task_min_hp[task_id-1]:
                b_idx = tugboat_base_assignment[tug_k]
                # Calculate start time based on current route
                if not current_sol.routes[tug_k]:
                    prev_node = b_idx
                    prev_finish = 0
                else:
                    prev_node = current_sol.routes[tug_k][-1]
                    # This is an approximation; in a real scenario we'd track the last finish time
                    # Here we assume the operator will be applied to the end of the route
                    continue # Focus on idle tugs for this specific heuristic logic
                
                t_arrival = time_matrix.get(f"{prev_node}_{task_id}", 1e6)
                start_time = max(prev_finish + t_arrival, problem_state['task_time_window_lower'][task_id-1])
                
                feasible, st = is_feasible(tug_k, [task_id], {task_id: start_time})
                if feasible:
                    return AppendTaskOperator(tugboat_ids=tug_k, task_id=task_id, start_time=st), algorithm_data

    return None, algorithm_data
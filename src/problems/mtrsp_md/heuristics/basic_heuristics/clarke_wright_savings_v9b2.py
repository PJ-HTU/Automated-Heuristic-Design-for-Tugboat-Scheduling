def clarke_wright_savings_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base Clarke-Wright Savings heuristic.
    Identifies pairs of tasks that, when served sequentially by the same tugboat, 
    maximize travel time savings while respecting base-return constraints.
    """
    import math

    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix (Multi-Base adapted)
    # Savings S_ij = Time(Base -> j) + Time(i -> Base) - Time(i -> j)
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # We calculate savings relative to each possible tugboat/base
            for k in range(num_tugboats):
                b = tug_base[k]  # Negative index
                dest_node = num_tasks + abs(b)
                
                key_b_j = f"{b}_{j}"
                key_i_dest = f"{i}_{dest_node}"
                key_i_j = f"{i}_{j}"
                
                if all(key in time_matrix for key in [key_b_j, key_i_dest, key_i_j]):
                    s_val = time_matrix[key_b_j] + time_matrix[key_i_dest] - time_matrix[key_i_j]
                    if s_val > 0:
                        savings.append({
                            's': s_val,
                            'i': i,
                            'j': j,
                            'k': k
                        })

    # Sort savings in descending order
    savings.sort(key=lambda x: x['s'], reverse=True)

    # 4. Attempt to apply the best feasible saving
    for entry in savings:
        task_i, task_j, tug_id = entry['i'], entry['j'], entry['k']
        base_id = tug_base[tug_id]
        
        # Check if tugboat k can handle the horsepower of both (if they were solo)
        # In this heuristic, we look for a simple sequence for one tugboat
        if tug_hp[tug_id] < task_min_hp[task_i - 1] or tug_hp[tug_id] < task_min_hp[task_j - 1]:
            continue
            
        # Check time window feasibility for the sequence: Base -> task_i -> task_j -> Base
        t_start_i = max(problem_state['task_time_window_lower'][task_i-1], 
                        time_matrix.get(f"{base_id}_{task_i}", 0))
        
        if t_start_i > problem_state['task_time_window_upper'][task_i-1]:
            continue
            
        t_arrival_j = t_start_i + problem_state['task_service_time'][task_i-1] + time_matrix.get(f"{task_i}_{task_j}", 0)
        t_start_j = max(problem_state['task_time_window_lower'][task_j-1], t_arrival_j)
        
        if t_start_j <= problem_state['task_time_window_upper'][task_j-1]:
            # Found a feasible sequence for tugboat k
            # If task_i is already in a route, we try to append task_j
            route_k = current_sol.routes[tug_id]
            
            if not route_k:
                # Start new route with task_i, then task_j will be added next iteration or now
                # To keep it as an Operator, we perform one action: Append task_i
                from copy import deepcopy
                return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_i, start_time=t_start_i), algorithm_data
            
            elif route_k[-1] == task_i and task_j not in served_tasks:
                # task_i is the last in k's route, append task_j
                return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_j, start_time=t_start_j), algorithm_data

    # 5. Fallback: If no high-saving pairs, try to initialize any unserved task
    for t_id in unserved_tasks:
        for k in range(num_tugboats):
            if tug_hp[k] >= task_min_hp[t_id-1]:
                b = tug_base[k]
                arrival_time = time_matrix.get(f"{b}_{t_id}", 0)
                start_time = max(arrival_time, problem_state['task_time_window_lower'][t_id-1])
                if start_time <= problem_state['task_time_window_upper'][t_id-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=t_id, start_time=start_time), algorithm_data

    return None, algorithm_data
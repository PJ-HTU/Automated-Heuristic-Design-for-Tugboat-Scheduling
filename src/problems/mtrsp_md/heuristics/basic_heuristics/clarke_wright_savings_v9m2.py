import math

def clarke_wright_savings_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base Clarke-Wright Savings heuristic to merge routes or tasks 
    based on transit time reductions.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        # If all tasks served, return a dummy operator or algorithm-specific logic
        # Here we attempt a re-insertion or just return (No-op equivalent)
        return None, algorithm_data

    # 3. Calculate Savings for Unserved Tasks
    # Savings S_ij = Cost(Base, i) + Cost(Base, j) - Cost(i, j)
    # We prioritize tasks that are 'far' from base but 'close' to each other
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # Use average base distance for multi-base estimation
            avg_dist_i = sum(time_matrix.get(f"{b}_{i}", 0) for b in range(-1, -problem_state['num_bases']-1, -1)) / problem_state['num_bases']
            avg_dist_j = sum(time_matrix.get(f"{b}_{j}", 0) for b in range(-1, -problem_state['num_bases']-1, -1)) / problem_state['num_bases']
            dist_ij = time_matrix.get(f"{i}_{j}", problem_state['big_M'])
            
            s_val = avg_dist_i + avg_dist_j - dist_ij
            savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to insert the best saving task into an existing route
    # Or start a new route if possible
    for _, task_id, _ in savings:
        # Try to find a tugboat that can accommodate this task
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tugboat_base_assignment[k]
            
            # Check Horsepower (Simplified check for heuristic)
            if tug_hp[k] < task_min_hp[task_id - 1]:
                continue
                
            # Determine insertion position (Append for Clarke-Wright logic)
            prev_node = route[-1] if route else base_id
            travel_key = f"{prev_node}_{task_id}"
            arrival_time = current_sol.task_start_times.get(prev_node, 0) + travel_key # Simplified
            
            # Check Time Window
            t_start = max(problem_state['task_time_window_lower'][task_id-1], 
                         (current_sol.task_start_times.get(prev_node, 0) + 
                          problem_state['task_service_time'][prev_node-1] if route else 0) + 
                          time_matrix.get(travel_key, 0))
            
            if t_start <= problem_state['task_time_window_upper'][task_id-1]:
                # Found a feasible insertion
                from solution_classes import AppendTaskOperator # Assumed implicit
                op = AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=t_start)
                
                # Update algorithm data to track explored savings
                algorithm_data['last_saving_task'] = task_id
                return op, algorithm_data

    # 5. Fallback: If no high-saving pairs work, try simple greedy append for the first unserved
    if unserved_tasks:
        target_task = unserved_tasks[0]
        for k in range(num_tugboats):
            if tug_hp[k] >= task_min_hp[target_task-1]:
                op = AppendTaskOperator(tugboat_ids=k, task_id=target_task, start_time=problem_state['task_time_window_lower'][target_task-1])
                return op, algorithm_data

    return None, algorithm_data
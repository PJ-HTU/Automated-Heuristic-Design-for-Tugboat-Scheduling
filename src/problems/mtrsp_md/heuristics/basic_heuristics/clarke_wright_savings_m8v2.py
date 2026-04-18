import math

def clarke_wright_savings_m8v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base adaptation of the Clarke-and-Wright Savings algorithm.
    Focuses on merging task sequences based on travel time reductions.
    """
    # 1. Extract necessary data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    min_hp = problem_state['task_min_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']

    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]

    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Calculate Savings: S(i, j) = d(Base, i) + d(j, Base) - d(i, j)
    # Since we have multiple bases, we evaluate savings for each tugboat's perspective
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            
            # Check for potential savings across all tugboats
            for k in range(num_tugboats):
                base_id = tug_base_map[k]
                dest_node = num_tasks + abs(base_id)
                
                # Get travel times from matrix
                key_b_i = f"{base_id}_{i}"
                key_i_j = f"{i}_{j}"
                key_j_d = f"{j}_{dest_node}"
                
                if all(key in time_matrix for key in [key_b_i, key_i_j, key_j_d]):
                    s_val = time_matrix[key_b_i] + time_matrix[f"{j}_{dest_node}"] - time_matrix[key_i_j]
                    if s_val > 0:
                        savings.append({
                            'savings': s_val,
                            'i': i,
                            'j': j,
                            'k': k,
                            'arrival_i': time_matrix[key_b_i],
                            'arrival_j': time_matrix[key_b_i] + task_duration[i-1] + time_matrix[key_i_j]
                        })

    # Sort savings in descending order
    savings.sort(key=lambda x: x['savings'], reverse=True)

    # 3. Attempt to apply the best feasible saving (merge)
    for save in savings:
        task_i, task_j, k = save['i'], save['j'], save['k']
        
        # Check if tugboat k can handle task_i then task_j
        # Time Window Constraint for i
        start_i = max(task_tw_lower[task_i-1], save['arrival_i'])
        if start_i > task_tw_upper[task_i-1]: continue
        
        # Time Window Constraint for j
        arrival_j = start_i + task_duration[task_i-1] + time_matrix[f"{task_i}_{task_j}"]
        start_j = max(task_tw_lower[task_j-1], arrival_j)
        if start_j > task_tw_upper[task_j-1]: continue
        
        # Check Horsepower (Simplify: can tugboat k satisfy task_i and task_j requirements? 
        # Note: In MTRSP-MB, tasks might need collaborative tugboats. We check if k can be the 'lead')
        if tug_hp[k] < min_hp[task_i-1] or tug_hp[k] < min_hp[task_j-1]:
            continue

        # Check if tugboat k is available (not already in a route)
        if len(current_sol.routes[k]) == 0:
            # Construct a route: Base -> i -> j -> Base
            # We use the AppendTaskOperator twice or InsertTaskOperator
            # To strictly follow the requested structure, we return one operator.
            # We will "Append" task_i to tugboat k. The next iteration of the hyper-heuristic 
            # will likely pick up task_j due to the high savings value stored in algorithm_data.
            
            algorithm_data['last_cw_saving'] = save
            
            from copy import deepcopy
            # Return an AppendTaskOperator for the first task in the sequence
            from abc import ABC, abstractmethod
            # Assuming the environment has AppendTaskOperator available as defined in the prompt
            return AppendTaskOperator(tugboat_ids=k, task_id=task_i, start_time=start_i), algorithm_data

    # 4. Fallback: If no merge savings found, try a simple base-to-task assignment for the most urgent task
    uncompleted_tasks.sort(key=lambda t: task_tw_lower[t-1])
    for t_id in uncompleted_tasks:
        for k in range(num_tugboats):
            if len(current_sol.routes[k]) == 0:
                base_id = tug_base_map[k]
                t_arrival = time_matrix.get(f"{base_id}_{t_id}", 0)
                t_start = max(task_tw_lower[t_id-1], t_arrival)
                if t_start <= task_tw_upper[t_id-1] and tug_hp[k] >= min_hp[t_id-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=t_id, start_time=t_start), algorithm_data

    return None, algorithm_data
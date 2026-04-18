import math

def multi_base_savings_n8r1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-and-Wright Savings inspired heuristic adapted for Multi-Base constraints.
    Strategy: Identifies pairs of tasks (i, j) that, if served sequentially by the same tugboat,
    maximize fuel and time savings compared to returning to the base between them.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    current_sol = problem_state['current_solution']

    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # S_ij = d(Base, i) + d(i, Base) - d(i, j)
    # Since it's multi-base, savings depend on the base 'b'
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # Check for potential base assignments
            for b_idx in range(1, problem_state['num_bases'] + 1):
                base_node = -b_idx
                return_node = num_tasks + b_idx
                
                # Retrieve travel times from matrix
                key_base_i = f"{base_node}_{i}"
                key_i_return = f"{i}_{return_node}"
                key_i_j = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_base_i, key_i_return, key_i_j]):
                    # Calculate fuel-weighted savings (distance/time * horsepower * beta)
                    # For simplicity in heuristic, we use time as a proxy for savings
                    val = time_matrix[key_i_return] + time_matrix[f"{base_node}_{j}"] - time_matrix[key_i_j]
                    if val > 0:
                        savings.append((val, i, j, b_idx))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to apply the best savings pair
    for _, task_i, task_j, base_idx in savings:
        # Find an available tugboat from this base
        suitable_tugboats = [k for k, b in enumerate(tugboat_base_assignment) if b == -base_idx]
        
        for tug_id in suitable_tugboats:
            route = current_sol.routes[tug_id]
            
            # Case: Tugboat is empty, we can start a sequence with i -> j
            if len(route) == 0:
                # Check if tugboat can satisfy horsepower alone or needs collab
                if tugboat_hp[tug_id] >= task_min_hp[task_i - 1]:
                    # Check time feasibility for task i
                    t_arrival_i = time_matrix[f"{-base_idx}_{task_i}"]
                    t_start_i = max(t_arrival_i, task_tw_lower[task_i - 1])
                    
                    if t_start_i <= task_tw_upper[task_i - 1]:
                        # Check time feasibility for task j
                        t_arrival_j = t_start_i + task_duration[task_i - 1] + time_matrix[f"{task_i}_{task_j}"]
                        t_start_j = max(t_arrival_j, task_tw_lower[task_j - 1])
                        
                        if t_start_j <= task_tw_upper[task_j - 1]:
                            # Return AppendTask for the first task in the sequence
                            # The next iteration of the hyper-heuristic will naturally seek to append j
                            return AppendTaskOperator(tug_id, task_i, t_start_i), algorithm_data

            # Case: Tugboat ends at task i, we want to append task j
            elif route[-1] == task_i and task_j not in served_tasks:
                # Calculate current time at end of task i
                t_start_i = current_sol.task_start_times[task_i]
                t_arrival_j = t_start_i + task_duration[task_i - 1] + time_matrix[f"{task_i}_{task_j}"]
                t_start_j = max(t_arrival_j, task_tw_lower[task_j - 1])
                
                if t_start_j <= task_tw_upper[task_j - 1]:
                    # Check horsepower
                    if tugboat_hp[tug_id] >= task_min_hp[task_j - 1]:
                        return AppendTaskOperator(tug_id, task_j, t_start_j), algorithm_data

    # 5. Fallback: If no savings pairs feasible, pick an unserved task and assign to nearest available tugboat
    for task_id in unserved_tasks:
        for tug_id in range(num_tugboats):
            base_id = tugboat_base_assignment[tug_id]
            route = current_sol.routes[tug_id]
            
            # Determine last location
            last_loc = base_id if not route else route[-1]
            time_key = f"{last_loc}_{task_id}"
            
            if time_key in time_matrix:
                arrival = (current_sol.task_start_times.get(last_loc, 0) + 
                           (task_duration[last_loc-1] if last_loc > 0 else 0) + 
                           time_matrix[time_key])
                start_t = max(arrival, task_tw_lower[task_id-1])
                
                if start_t <= task_tw_upper[task_id-1] and tugboat_hp[tug_id] >= task_min_hp[task_id-1]:
                    return AppendTaskOperator(tug_id, task_id, start_t), algorithm_data

    return None, algorithm_data
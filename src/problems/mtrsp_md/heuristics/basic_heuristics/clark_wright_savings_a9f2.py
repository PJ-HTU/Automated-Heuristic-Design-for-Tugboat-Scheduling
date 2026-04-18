import math

def clark_wright_savings_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clark-Wright Savings-based heuristic adapted for Multi-Base constraints.
    Focuses on maximizing travel savings while respecting base assignments and horsepower needs.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Calculate Savings Matrix
    # S[i, j, b] = d(b, i) + d(j, b_dest) - d(i, j)
    # We use a simplified version: focus on task-to-task transitions that save time relative to base returns
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            
            # For each base, calculate potential savings
            for b_idx in range(1, problem_state['num_bases'] + 1):
                base_start = -b_idx
                base_end = num_tasks + b_idx
                
                key_bi = f"{base_start}_{i}"
                key_jb = f"{j}_{base_end}"
                key_ij = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_bi, key_jb, key_ij]):
                    s_val = time_matrix[key_bi] + time_matrix[key_jb] - time_matrix[key_ij]
                    if s_val > 0:
                        savings.append(((i, j), s_val, b_idx))
    
    # Sort savings in descending order
    savings.sort(key=lambda x: x[1], reverse=True)

    # 3. Attempt to apply the best feasible saving
    for (task_i, task_j), val, b_idx in savings:
        # Find available tugboats from this base
        base_tugs = [k for k, b in enumerate(tug_base_map) if b == -b_idx]
        
        for k_id in base_tugs:
            route = current_sol.routes[k_id]
            
            # Strategy: If route is empty, try to start a new route with (i, j)
            # If route ends with i, try to append j
            if len(route) == 0:
                # Check feasibility for starting a route with task_i then task_j
                # 1. Time feasibility
                t_arrival_i = time_matrix.get(f"{-b_idx}_{task_i}", 0)
                t_start_i = max(t_arrival_i, problem_state['task_time_window_lower'][task_i-1])
                
                if t_start_i > problem_state['task_time_window_upper'][task_i-1]: continue
                
                t_arrival_j = t_start_i + problem_state['task_service_time'][task_i-1] + time_matrix.get(f"{task_i}_{task_j}", 0)
                t_start_j = max(t_arrival_j, problem_state['task_time_window_lower'][task_j-1])
                
                if t_start_j <= problem_state['task_time_window_upper'][task_j-1]:
                    # Check horsepower for task_i (simple check: can tug k_id handle it?)
                    # If not, this operator specifically handles the routing aspect
                    # We use AppendTaskOperator to add task_i first if it's not there
                    if task_i not in current_sol.task_tugboats:
                        if tug_hp[k_id] >= task_min_hp[task_i-1]:
                            return AppendTaskOperator(k_id, task_i, t_start_i), algorithm_data
                    elif task_j not in current_sol.task_tugboats:
                        # If i is already done by someone, and k_id is at i, move to j
                        if len(route) > 0 and route[-1] == task_i:
                             return AppendTaskOperator(k_id, task_j, t_start_j), algorithm_data

    # 4. Fallback: If no complex savings work, try simple "Return to Base" logic for unserved tasks
    # This is part of the "Sweep" logic to ensure coverage
    for t_id in uncompleted_tasks:
        for k_id, b_val in enumerate(tug_base_map):
            # Try to find a tugboat that can serve this uncompleted task as its first task
            if len(current_sol.routes[k_id]) == 0:
                arrival = time_matrix.get(f"{b_val}_{t_id}", 999)
                start_time = max(arrival, problem_state['task_time_window_lower'][t_id-1])
                if start_time <= problem_state['task_time_window_upper'][t_id-1] and tug_hp[k_id] >= task_min_hp[t_id-1]:
                    return AppendTaskOperator(k_id, t_id, start_time), algorithm_data

    return None, algorithm_data
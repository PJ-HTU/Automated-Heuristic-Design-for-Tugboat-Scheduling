import math

def multi_base_savings_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Savings-based heuristic adapted for Multi-Base Tugboat Routing.
    Strategy: UNEXPLORED - Clark and Wright Savings adaptation.
    Focuses on calculating fuel/time savings of linking task i and task j.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    current_sol = problem_state['current_solution']
    
    # Identify unassigned tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Calculate Savings for pairs of unassigned tasks
    # Savings S_ij = Cost(Base, i) + Cost(j, Base) - Cost(i, j)
    # We use time_matrix as a proxy for fuel/distance
    savings_list = []
    for i in unassigned_tasks:
        for j in unassigned_tasks:
            if i == j: continue
            
            # For each base, calculate potential savings
            for b_idx in range(1, num_bases + 1):
                base_node = -b_idx
                dest_node = num_tasks + b_idx
                
                key_bi = f"{base_node}_{i}"
                key_jd = f"{j}_{dest_node}"
                key_ij = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_bi, key_jd, key_ij]):
                    # Savings: removing the return leg of i and the departure leg of j
                    s_val = time_matrix[f"{i}_{dest_node}"] + time_matrix[f"{base_node}_{j}"] - time_matrix[key_ij]
                    if s_val > 0:
                        savings_list.append((s_val, i, j, b_idx))
    
    # Sort savings in descending order
    savings_list.sort(key=lambda x: x[0], reverse=True)

    # 3. Attempt to apply the best saving
    for _, task_i, task_j, base_idx in savings_list:
        # Find available tugboats from this base
        suitable_tugs = [k for k, b in enumerate(tugboat_base_assignment) if b == -base_idx]
        
        # Check if we can find a tugboat to link these two
        for k_id in suitable_tugs:
            route = current_sol.routes[k_id]
            
            # Simple case: Tugboat is idle, we try to start a route with i -> j
            if not route:
                # Check feasibility for task_i
                arr_i = time_matrix[f"{-base_idx}_{task_i}"]
                start_i = max(arr_i, task_tw_lower[task_i - 1])
                if start_i > task_tw_upper[task_i - 1]: continue
                
                # Check feasibility for task_j
                arr_j = start_i + task_duration[task_i - 1] + time_matrix[f"{task_i}_{task_j}"]
                start_j = max(arr_j, task_tw_lower[task_j - 1])
                if start_j > task_tw_upper[task_j - 1]: continue
                
                # Check collaborative HP requirements (simplified: check if k_id is enough or needs more)
                if tugboat_hp[k_id] >= task_min_hp[task_i - 1] and tugboat_hp[k_id] >= task_min_hp[task_j - 1]:
                    # Return Operator to append first task, subsequent logic will handle j
                    # Or use a logic to return an operator that could technically be a sequence
                    # Here we return AppendTask for the first task in the savings pair
                    return AppendTaskOperator(k_id, task_i, start_i), algorithm_data

            # Case: task_i is already the end of a route, and we want to add task_j
            elif route[-1] == task_i:
                # Calculate start time for task_i (already in solution)
                start_i = current_sol.task_start_times[task_i]
                arr_j = start_i + task_duration[task_i - 1] + time_matrix[f"{task_i}_{task_j}"]
                start_j = max(arr_j, task_tw_lower[task_j - 1])
                
                if start_j <= task_tw_upper[task_j - 1]:
                    # Check if tugboat capacity allows (HP and max tugs)
                    current_tugs_j = current_sol.task_tugboats.get(task_j, [])
                    if len(current_tugs_j) < task_max_tugs[task_j - 1]:
                        return AppendTaskOperator(k_id, task_j, start_j), algorithm_data

    # 4. Fallback: If no good savings link found, pick the most "isolated" task and assign it
    # (Diversity: using geographic dispersion logic)
    if unassigned_tasks:
        target_task = unassigned_tasks[0]
        for k_id, b_val in enumerate(tugboat_base_assignment):
            # Try to find any valid tugboat to start this task
            arr_time = time_matrix.get(f"{b_val}_{target_task}", 999)
            start_time = max(arr_time, task_tw_lower[target_task - 1])
            if start_time <= task_tw_upper[target_task - 1]:
                return AppendTaskOperator(k_id, target_task, start_time), algorithm_data

    return None, algorithm_data
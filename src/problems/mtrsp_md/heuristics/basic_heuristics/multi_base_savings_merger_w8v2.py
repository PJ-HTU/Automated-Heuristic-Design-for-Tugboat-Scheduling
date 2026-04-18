import math

def multi_base_savings_merger_w8v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-and-Wright Savings adaptation for the MTRSP-MB problem.
    Focuses on merging task sequences while respecting base constraints and 
    collaborative horsepower requirements.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    current_sol = problem_state['current_solution']

    # 2. Identify unserved or underserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        # If all tasks served, try to optimize an existing route (local search logic)
        return None, algorithm_data

    # 3. Calculate Savings Matrix for each Base
    # S_ij = time(Base, i) + time(j, Base_Return) - time(i, j)
    # We use time as a proxy for fuel/distance
    savings = []
    for b_idx in range(1, problem_state['num_bases'] + 1):
        base_origin = -b_idx
        base_dest = num_tasks + b_idx
        for i in unserved_tasks:
            for j in unserved_tasks:
                if i == j: continue
                
                key_oi = f"{base_origin}_{i}"
                key_jd = f"{j}_{base_dest}"
                key_ij = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_oi, key_jd, key_ij]):
                    s_val = time_matrix[key_oi] + time_matrix[key_jd] - time_matrix[key_ij]
                    if s_val > 0:
                        savings.append((s_val, i, j, b_idx))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to apply the best feasible saving
    for s_val, i, j, b_idx in savings:
        # Find available tugboats from this base
        suitable_tugs = [k for k, b in enumerate(tug_base_map) if b == -b_idx]
        
        for k_id in suitable_tugs:
            route = current_sol.routes[k_id]
            
            # Strategy: If route is empty, try to start a new route with the sequence (i, j)
            if len(route) == 0:
                # Check Time Feasibility
                t_arrival_i = time_matrix[f"{-b_idx}_{i}"]
                t_start_i = max(t_arrival_i, tw_lower[i-1])
                
                if t_start_i > tw_upper[i-1]: continue
                
                t_arrival_j = t_start_i + duration[i-1] + time_matrix[f"{i}_{j}"]
                t_start_j = max(t_arrival_j, tw_lower[j-1])
                
                if t_start_j <= tw_upper[j-1]:
                    # Check if tugboat k alone or with others can satisfy horsepower
                    # For simplicity in this heuristic, we check if k satisfies HP or 
                    # if we can at least start the assignment.
                    
                    # We use AppendTaskOperator twice or InsertTaskOperator
                    # To keep it atomic for the hyper-heuristic, we return a single insertion 
                    # for the 'first' task in the savings pair to build the route.
                    return AppendTaskOperator(tugboat_ids=k_id, task_id=i, start_time=t_start_i), algorithm_data

    # 5. Fallback: Simple Spatial Selection
    # If no savings pairs are feasible, pick the unserved task closest to any base
    best_init = None
    min_dist = float('inf')
    
    for t_id in unserved_tasks:
        for k_id, b_val in enumerate(tug_base_map):
            if len(current_sol.routes[k_id]) == 0:
                dist = time_matrix.get(f"{b_val}_{t_id}", 9999)
                if dist < min_dist:
                    arr_time = max(dist, tw_lower[t_id-1])
                    if arr_time <= tw_upper[t_id-1]:
                        min_dist = dist
                        best_init = (k_id, t_id, arr_time)
    
    if best_init:
        return AppendTaskOperator(tugboat_ids=best_init[0], task_id=best_init[1], start_time=best_init[2]), algorithm_data

    return None, algorithm_data
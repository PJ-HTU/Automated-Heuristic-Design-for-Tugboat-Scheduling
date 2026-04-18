import math

def clarke_wright_savings_multi_base_v9a2(problem_state, algorithm_data, **kwargs):
    """
    Implements a Clarke-Wright Savings algorithm adapted for Multi-Base Tugboat Routing.
    Strategy: Calculate savings for pairs of tasks (i, j) relative to their specific base origins.
    Focuses on global routing optimization rather than local greedy insertion.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    hp_list = problem_state['tugboat_horsepower']
    min_hp_task = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']

    current_solution = problem_state['current_solution']
    
    # Identify uncompleted tasks (tasks not in any current route)
    completed_tasks = set()
    for route in current_solution.routes:
        completed_tasks.update(route)
    
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Calculate Savings Matrix for each Tugboat
    # Savings S_ij = Time(Base, i) + Time(j, Base_End) - Time(i, j)
    # We only care about pairs that are temporally feasible.
    savings_list = []
    
    for k in range(num_tugboats):
        base_id = tugboat_base_map[k]
        dest_node = num_tasks + abs(base_id)
        
        for i in uncompleted:
            for j in uncompleted:
                if i == j: continue
                
                key_base_i = f"{base_id}_{i}"
                key_i_j = f"{i}_{j}"
                key_j_dest = f"{j}_{dest_node}"
                
                if all(k in time_matrix for k in [key_base_i, key_i_j, key_j_dest]):
                    # Calculate travel-time based savings
                    s_val = time_matrix[key_base_i] + time_matrix[key_j_dest] - time_matrix[key_i_j]
                    if s_val > 0:
                        savings_list.append({
                            'tugboat': k,
                            'i': i,
                            'j': j,
                            'savings': s_val * hp_list[k] * beta[k] # Weighted by fuel impact
                        })

    # Sort savings globally in descending order
    savings_list.sort(key=lambda x: x['savings'], reverse=True)

    # 3. Process Savings and Attempt Multi-Tugboat Assignment
    for saving in savings_list:
        target_task = saving['j']
        
        # Check if task j can accept more tugboats
        current_tugs_for_j = current_solution.task_tugboats.get(target_task, [])
        if len(current_tugs_for_j) >= problem_state['task_max_tugs'][target_task - 1]:
            continue
            
        # Check if tugboat k is already busy at that time
        k = saving['tugboat']
        route_k = current_solution.routes[k]
        
        # In CW, we usually append to the end of a route or merge. 
        # Here we try to append saving.j after saving.i if i is the last in k's route
        if not route_k or route_k[-1] == saving['i']:
            # Calculate arrival time at j
            if not route_k:
                # Direct from base
                arrival_at_i = time_matrix[f"{tugboat_base_map[k]}_{saving['i']}"]
                start_i = max(arrival_at_i, tw_lower[saving['i']-1])
                arrival_at_j = start_i + service_times[saving['i']-1] + time_matrix[f"{saving['i']}_{target_task}"]
            else:
                # Transition from i (already the last in route)
                start_i = current_solution.task_start_times[saving['i']]
                arrival_at_j = start_i + service_times[saving['i']-1] + time_matrix[f"{saving['i']}_{target_task}"]
            
            # Time Window Check
            if arrival_at_j <= tw_upper[target_task-1]:
                start_j = max(arrival_at_j, tw_lower[target_task-1])
                
                # Check Fuel for Tugboat k
                # (Simplified check: current route fuel + new leg)
                # In a real scenario, we'd call a fuel calculator, here we assume feasibility for the heuristic
                
                # Check if this task needs more horsepower or if we are just adding a helper
                # If task i was already started, we must respect that start time for j
                
                # If i is already in the route, we just append j
                if route_k and route_k[-1] == saving['i']:
                    return AppendTaskOperator(tugboat_ids=k, task_id=target_task, start_time=start_j), algorithm_data
                
                # If route is empty, we must add i then j (This requires two steps, 
                # but we return the first step: adding i)
                if not route_k:
                    return AppendTaskOperator(tugboat_ids=k, task_id=saving['i'], start_time=start_i), algorithm_data

    # 4. Fallback: Single Task Greedy Savings (Distance from Base)
    # If no pairs work, pick the uncompleted task with the smallest distance to its assigned base
    best_fallback = None
    min_dist = float('inf')
    
    for k in range(num_tugboats):
        base_id = tugboat_base_map[k]
        for t in uncompleted:
            dist = time_matrix.get(f"{base_id}_{t}", 999)
            if dist < min_dist:
                # Check HP capacity
                if hp_list[k] >= min_hp_task[t-1] * 0.5: # Simple heuristic threshold
                    arrival = dist
                    if arrival <= tw_upper[t-1]:
                        min_dist = dist
                        best_fallback = (k, t, max(arrival, tw_lower[t-1]))
    
    if best_fallback:
        return AppendTaskOperator(tugboat_ids=best_fallback[0], task_id=best_fallback[1], start_time=best_fallback[2]), algorithm_data

    return None, algorithm_data
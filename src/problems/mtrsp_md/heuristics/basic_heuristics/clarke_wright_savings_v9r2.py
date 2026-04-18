import math

def clarke_wright_savings_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements the Clarke-Wright Savings algorithm adapted for Multi-Base Tugboat Routing.
    Calculates savings for merging task sequences based on base-specific travel times.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    base_assignments = problem_state['tugboat_base_assignment']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Calculate Savings for each base
    # Savings S_ij = d(Base, i) + d(j, Base) - d(i, j)
    # We use time as a proxy for distance/cost
    savings = []
    for b_idx in range(1, problem_state['num_bases'] + 1):
        base_origin = -b_idx
        base_dest = num_tasks + b_idx
        
        for i in uncompleted_tasks:
            for j in uncompleted_tasks:
                if i == j: continue
                
                key_start = f"{base_origin}_{i}"
                key_mid = f"{i}_{j}"
                key_end = f"{j}_{base_dest}"
                
                if key_start in time_matrix and key_mid in time_matrix and key_end in time_matrix:
                    # Saving is returning to base from i and going to j from base VS going i->j
                    s_val = time_matrix.get(f"{i}_{base_dest}", 0) + time_matrix.get(f"{base_origin}_{j}", 0) - time_matrix[key_mid]
                    if s_val > 0:
                        savings.append((s_val, i, j, b_idx))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 3. Try to apply the best feasible saving (Merge)
    # For simplicity in a single heuristic call, we pick the top feasible merge or a single best insertion
    for s_val, i, j, b_idx in savings:
        # Find a tugboat k belonging to base -b_idx
        eligible_tugs = [k for k, b in enumerate(base_assignments) if b == -b_idx]
        
        for k in eligible_tugs:
            route = current_sol.routes[k]
            # Check if we can append i then j, or if i is already at the end of k's route
            
            # Scenario: Tugboat k is empty, we try to add sequence i -> j
            if not route:
                # Validate i and j together
                t_i_start = max(problem_state['task_time_window_lower'][i-1], time_matrix.get(f"{-b_idx}_{i}", 0))
                t_i_end = t_i_start + problem_state['task_service_time'][i-1]
                t_j_start = max(problem_state['task_time_window_lower'][j-1], t_i_end + time_matrix.get(f"{i}_{j}", 0))
                
                if t_i_start <= problem_state['task_time_window_upper'][i-1] and \
                   t_j_start <= problem_state['task_time_window_upper'][j-1]:
                    
                    # Create operator to add the first task 'i'
                    # The next iteration of the hyper-heuristic will naturally seek to add 'j'
                    from typing import Union
                    return AppendTaskOperator(tugboat_ids=k, task_id=i, start_time=t_i_start), algorithm_data

    # 4. Fallback: If no savings-based merge is found, perform a base-aware single task append
    for task_id in uncompleted_tasks:
        for k in range(num_tugboats):
            base_id = base_assignments[k]
            route = current_sol.routes[k]
            
            # Determine last node
            if not route:
                last_node = base_id
                arrival_at_last = 0
            else:
                last_node = route[-1]
                arrival_at_last = current_sol.task_start_times[last_node] + problem_state['task_service_time'][last_node-1]
            
            travel_key = f"{last_node}_{task_id}"
            if travel_key in time_matrix:
                start_time = max(problem_state['task_time_window_lower'][task_id-1], arrival_at_last + time_matrix[travel_key])
                if start_time <= problem_state['task_time_window_upper'][task_id-1]:
                    # Check horsepower (Simplified: check if this tugboat helps reach the goal)
                    return AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
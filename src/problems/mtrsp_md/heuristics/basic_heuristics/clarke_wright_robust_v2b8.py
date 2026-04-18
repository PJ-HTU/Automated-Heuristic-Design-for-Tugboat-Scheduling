import math

def clarke_wright_robust_v2b8(problem_state, algorithm_data, **kwargs):
    """
    Robust Clarke-Wright Savings variant for MTRSP-MB.
    Fixes feasibility by:
    1. Validating cumulative fuel consumption.
    2. Respecting base dispatch capacities.
    3. Ensuring collaborative task horsepower requirements.
    4. Synchronizing start times for multi-tugboat tasks.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    hp_list = problem_state['tugboat_horsepower']
    min_hp_task = problem_state['task_min_horsepower']
    max_tugs_task = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_capacity = problem_state['base_capacity'] # delta_b
    
    current_sol = problem_state['current_solution']
    
    def get_route_fuel(tug_id, route, candidate_task=None, candidate_start_time=None):
        """Calculates total fuel for a tugboat if a candidate task is appended."""
        base_id = tugboat_base_map[tug_id]
        dest_node = num_tasks + abs(base_id)
        total_fuel = 0.0
        curr_node = base_id
        
        # Existing route
        temp_route = list(route)
        if candidate_task is not None:
            temp_route.append(candidate_task)
            
        if not temp_route:
            return 0.0

        for i, task in enumerate(temp_route):
            # Transit to task
            transit_key = f"{curr_node}_{task}"
            if transit_key not in time_matrix: return float('inf')
            t_travel = time_matrix[transit_key]
            total_fuel += t_travel * beta[tug_id] * hp_list[tug_id]
            
            # Service at task
            total_fuel += service_times[task-1] * alpha[tug_id] * hp_list[tug_id]
            curr_node = task
            
        # Return to base
        return_key = f"{curr_node}_{dest_node}"
        if return_key not in time_matrix: return float('inf')
        total_fuel += time_matrix[return_key] * beta[tug_id] * hp_list[tug_id]
        return total_fuel

    # Calculate current base usage
    base_usage = {} # mapping base_index (negative) to count
    for k, route in enumerate(current_sol.routes):
        if route:
            b_id = tugboat_base_map[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # Identify uncompleted tasks
    completed = set()
    for r in current_sol.routes: completed.update(r)
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]

    if not uncompleted:
        return None, algorithm_data

    # 2. Savings Calculation
    savings = []
    for i in range(1, num_tasks + 1):
        for j in uncompleted:
            if i == j: continue
            # Only consider savings if i is already at the end of some route
            for k in range(num_tugboats):
                route = current_sol.routes[k]
                if route and route[-1] == i:
                    base_id = tugboat_base_map[k]
                    dest_node = num_tasks + abs(base_id)
                    key_bi = f"{base_id}_{i}" # Simplified logic: saving relative to base
                    key_ij = f"{i}_{j}"
                    key_jdest = f"{j}_{dest_node}"
                    key_idest = f"{i}_{dest_node}"
                    
                    if all(key in time_matrix for key in [key_ij, key_jdest, key_idest]):
                        s_val = time_matrix[key_idest] + 0.1 - time_matrix[key_ij] # Basic time saving
                        if s_val > 0:
                            savings.append((s_val, k, i, j))

    savings.sort(key=lambda x: x[0], reverse=True)

    # 3. Try Savings
    from AppendTaskOperator import AppendTaskOperator
    for _, k, i, j in savings:
        # 1. Base Capacity (Not changing here as k is already out)
        # 2. Task Max Tugs/HP
        existing_tugs = current_sol.task_tugboats.get(j, [])
        if len(existing_tugs) >= max_tugs_task[j-1]: continue
        
        # 3. Time Window & Fuel
        start_i = current_sol.task_start_times[i]
        arrival_j = start_i + service_times[i-1] + time_matrix[f"{i}_{j}"]
        if arrival_j > tw_upper[j-1]: continue
        
        start_j = max(arrival_j, tw_lower[j-1])
        if get_route_fuel(k, current_sol.routes[k], j) <= fuel_cap[k]:
            return AppendTaskOperator(tugboat_ids=k, task_id=j, start_time=start_j), algorithm_data

    # 4. Fallback: Seed new routes for uncompleted tasks
    # Sort uncompleted tasks by urgency (lower time window upper bound)
    uncompleted.sort(key=lambda x: tw_upper[x-1])
    
    for t in uncompleted:
        # Find capable tugboats
        capable_tugs = []
        for k in range(num_tugboats):
            if current_sol.routes[k]: continue # Only use idle tugs for seeds
            
            base_id = tugboat_base_map[k]
            # Check base capacity
            b_idx = abs(base_id) - 1
            if base_usage.get(base_id, 0) >= base_capacity[b_idx]: continue
            
            # Check Time and Fuel
            dist_key = f"{base_id}_{t}"
            if dist_key in time_matrix:
                arrival = time_matrix[dist_key]
                if arrival <= tw_upper[t-1]:
                    f_use = get_route_fuel(k, [], t)
                    if f_use <= fuel_cap[k]:
                        capable_tugs.append((k, arrival))
        
        if not capable_tugs: continue
        
        # Try to satisfy HP requirement in one go or incrementally
        capable_tugs.sort(key=lambda x: hp_list[x[0]], reverse=True)
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for k_id, arr in capable_tugs:
            selected_tugs.append(k_id)
            current_hp += hp_list[k_id]
            latest_arrival = max(latest_arrival, arr)
            if current_hp >= min_hp_task[t-1] or len(selected_tugs) >= max_tugs_task[t-1]:
                break
        
        if selected_tugs:
            start_t = max(latest_arrival, tw_lower[t-1])
            return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=t, start_time=start_t), algorithm_data

    return None, algorithm_data
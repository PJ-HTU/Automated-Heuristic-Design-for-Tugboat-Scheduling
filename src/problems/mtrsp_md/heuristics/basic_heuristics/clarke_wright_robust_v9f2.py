def clarke_wright_robust_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Clarke-Wright Savings heuristic with rigorous feasibility checks for 
    Multi-Base Tugboat Routing (MTRSP-MB).
    """
    import math

    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Pre-calculate current base usage to respect delta_b
    # Base indices in problem are -1, -2, ... -p
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    for tid, route in enumerate(current_sol.routes):
        if len(route) > 0:
            home_base = tug_base_map[tid]
            base_usage[home_base] += 1

    # 3. Identify task status
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    def get_route_fuel(tug_id, current_route, next_task, start_time):
        """Calculates total fuel for a route if next_task is added, including return."""
        b_idx = abs(tug_base_map[tug_id])
        base_orig = -b_idx
        base_dest = num_tasks + b_idx
        hp = tug_hp[tug_id]
        
        total_fuel = 0.0
        curr_time = 0.0
        prev_node = base_orig
        
        # Calculate fuel for existing route
        temp_route = current_route + [next_task]
        for i, node in enumerate(temp_route):
            # Transit to node
            transit_key = f"{prev_node}_{node}"
            if transit_key not in time_matrix: return float('inf')
            t_travel = time_matrix[transit_key]
            total_fuel += t_travel * hp * tug_beta[tug_id]
            
            # Service at node
            s_time = start_time if node == next_task else current_sol.task_start_times[node]
            total_fuel += task_service_time[node-1] * hp * tug_alpha[tug_id]
            
            prev_node = node
            
        # Return to base
        return_key = f"{prev_node}_{base_dest}"
        if return_key not in time_matrix: return float('inf')
        total_fuel += time_matrix[return_key] * hp * tug_beta[tug_id]
        
        return total_fuel

    # 4. Generate Savings Matrix
    savings = []
    for b_idx in range(1, num_bases + 1):
        b_orig, b_dest = -b_idx, num_tasks + b_idx
        for i in range(1, num_tasks + 1):
            for j in range(1, num_tasks + 1):
                if i == j: continue
                keys = [f"{i}_{b_dest}", f"{b_orig}_{j}", f"{i}_{j}"]
                if all(k in time_matrix for k in keys):
                    s_val = time_matrix[keys[0]] + time_matrix[keys[1]] - time_matrix[keys[2]]
                    if s_val > 0:
                        savings.append((s_val, i, j, b_idx))
    savings.sort(key=lambda x: x[0], reverse=True)

    # 5. Attempt Savings-based Assignment
    for _, i, j, b_idx in savings:
        # We look for a case where i is at the end of a route and j is unassigned
        for tug_id, route in enumerate(current_sol.routes):
            if tug_base_map[tug_id] != -b_idx: continue
            if not route or route[-1] != i: continue
            if j in completed_tasks: continue

            # Feasibility Check: Time
            prev_start = current_sol.task_start_times[i]
            arrival = prev_start + task_service_time[i-1] + time_matrix[f"{i}_{j}"]
            start = max(arrival, problem_state['task_time_window_lower'][j-1])
            
            if start <= problem_state['task_time_window_upper'][j-1] and (start + task_service_time[j-1]) <= planning_horizon:
                # Feasibility Check: Fuel
                if get_route_fuel(tug_id, route, j, start) <= tug_fuel_cap[tug_id]:
                    return AppendTaskOperator(tugboat_ids=tug_id, task_id=j, start_time=start), algorithm_data

    # 6. Fallback: Standard Greedy for uncompleted tasks (Prioritize Base Capacity)
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    for t_id in uncompleted:
        # Check current HP assigned to this task (could be partially served)
        current_hp = sum(tug_hp[tid] for tid in current_sol.task_tugboats.get(t_id, []))
        if current_hp >= task_min_hp[t_id-1]: continue
        
        for b_idx in range(1, num_bases + 1):
            home_base = -b_idx
            # Check Base Capacity if this would be a new departure
            eligible_tugs = [k for k, b in enumerate(tug_base_map) if b == home_base]
            
            for tid in eligible_tugs:
                route = current_sol.routes[tid]
                # If route is empty, check base capacity
                if not route and base_usage[home_base] >= base_capacity[b_idx-1]:
                    continue
                
                prev_node = route[-1] if route else home_base
                transit_key = f"{prev_node}_{t_id}"
                if transit_key not in time_matrix: continue
                
                if not route:
                    arrival = time_matrix[transit_key]
                else:
                    arrival = current_sol.task_start_times[prev_node] + task_service_time[prev_node-1] + time_matrix[transit_key]
                
                start = max(arrival, problem_state['task_time_window_lower'][t_id-1])
                if start <= problem_state['task_time_window_upper'][t_id-1] and (start + task_service_time[t_id-1]) <= planning_horizon:
                    if get_route_fuel(tid, route, t_id, start) <= tug_fuel_cap[tid]:
                        # Check HP/Tug limits
                        if len(current_sol.task_tugboats.get(t_id, [])) < task_max_tugs[t_id-1]:
                            return AppendTaskOperator(tugboat_ids=tid, task_id=t_id, start_time=start), algorithm_data

    return None, algorithm_data
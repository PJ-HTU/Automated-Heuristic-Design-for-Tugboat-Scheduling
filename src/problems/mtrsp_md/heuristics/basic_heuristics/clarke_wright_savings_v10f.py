def clarke_wright_savings_v10f(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-Wright Savings heuristic for MTRSP-MB.
    Fixes feasibility regarding base capacity, fuel limits, and collaborative requirements.
    """
    import math

    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Pre-calculate current resource usage for feasibility checks
    # Base usage
    base_usage = {} # base_id (negative) -> count
    for k, b_id in enumerate(tug_base):
        if len(current_sol.routes[k]) > 0:
            base_usage[b_id] = base_usage.get(b_id, 0) + 1
    
    # Task fulfillment
    served_tasks = current_sol.task_tugboats # dict: task_id -> list of tugs
    
    def calculate_route_fuel(k, route):
        """Calculates total fuel for tugboat k following a specific route."""
        if not route: return 0.0
        b_id = tug_base[k]
        dest_node = num_tasks + abs(b_id)
        total_fuel = 0.0
        curr_time = 0.0
        
        # Departure
        prev_node = b_id
        for task_id in route:
            # Travel to task
            travel_key = f"{prev_node}_{task_id}"
            t_trav = time_matrix.get(travel_key, 0)
            total_fuel += t_trav * tug_beta[k] * tug_hp[k]
            
            # Service
            t_serv = problem_state['task_service_time'][task_id-1]
            total_fuel += t_serv * tug_alpha[k] * tug_hp[k]
            prev_node = task_id
            
        # Return to base
        return_key = f"{prev_node}_{dest_node}"
        total_fuel += time_matrix.get(return_key, 0) * tug_beta[k] * tug_hp[k]
        return total_fuel

    def is_time_feasible(k, route, new_task_id=None):
        """Checks time windows and planning horizon for a route."""
        temp_route = list(route)
        if new_task_id: temp_route.append(new_task_id)
        
        curr_time = 0.0
        prev_node = tug_base[k]
        for tid in temp_route:
            arrival = curr_time + time_matrix.get(f"{prev_node}_{tid}", 0)
            start = max(arrival, problem_state['task_time_window_lower'][tid-1])
            if start > problem_state['task_time_window_upper'][tid-1]:
                return False, None
            curr_time = start + problem_state['task_service_time'][tid-1]
            prev_node = tid
            
        # Check return time
        dest_node = num_tasks + abs(tug_base[k])
        final_arrival = curr_time + time_matrix.get(f"{prev_node}_{dest_node}", 0)
        if final_arrival > planning_horizon:
            return False, None
        
        return True, curr_time - problem_state['task_service_time'][temp_route[-1]-1]

    # 3. Identify candidate tasks (unserved or needing more HP/tugs)
    candidates = []
    for t in range(1, num_tasks + 1):
        t_idx = t - 1
        current_tugs = served_tasks.get(t, [])
        current_hp = sum(tug_hp[tk] for tk in current_tugs)
        
        if len(current_tugs) < task_max_tugs[t_idx] and current_hp < task_min_hp[t_idx]:
            candidates.append(t)

    if not candidates:
        return None, algorithm_data

    # 4. Savings Logic
    savings = []
    for i in range(1, num_tasks + 1):
        for j in candidates:
            if i == j: continue
            # Only consider i if it's already at the end of some route
            for k in range(num_tugboats):
                route = current_sol.routes[k]
                if route and route[-1] == i and j not in route:
                    b_id = tug_base[k]
                    dest_node = num_tasks + abs(b_id)
                    # S = d(i, base) + d(base, j) - d(i, j)
                    s_val = time_matrix.get(f"{i}_{dest_node}", 0) + \
                            time_matrix.get(f"{b_id}_{j}", 0) - \
                            time_matrix.get(f"{i}_{j}", 0)
                    if s_val > 0:
                        savings.append({'s': s_val, 'k': k, 'j': j})

    savings.sort(key=lambda x: x['s'], reverse=True)

    # 5. Try to apply best saving
    for move in savings:
        k, j = move['k'], move['j']
        # Fuel Check
        new_route = current_sol.routes[k] + [j]
        if calculate_route_fuel(k, new_route) <= tug_fuel_cap[k]:
            # Time Check
            feasible, start_time = is_time_feasible(k, current_sol.routes[k], j)
            if feasible:
                return AppendTaskOperator(tugboat_ids=k, task_id=j, start_time=start_time), algorithm_data

    # 6. Fallback: Initialize new routes for unserved tasks
    for t_id in candidates:
        for k in range(num_tugboats):
            # If boat is idle, check base capacity
            if not current_sol.routes[k]:
                b_id = tug_base[k]
                if base_usage.get(b_id, 0) >= base_cap[abs(b_id)-1]:
                    continue
            
            # Prevent duplicate assignment of same tug to same task
            if t_id in served_tasks and k in served_tasks[t_id]:
                continue

            # Check if tug can help (HP or Slot)
            feasible, start_time = is_time_feasible(k, current_sol.routes[k], t_id)
            if feasible:
                if calculate_route_fuel(k, current_sol.routes[k] + [t_id]) <= tug_fuel_cap[k]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=t_id, start_time=start_time), algorithm_data

    return None, algorithm_data
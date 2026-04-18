import math

def clarke_wright_robust_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-and-Wright Savings heuristic with strict feasibility checks 
    for fuel, base capacity, horsepower, and time windows.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    tugboat_base = problem_state['tugboat_base_assignment']
    hp_req = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_caps = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper: Calculate fuel for a specific tugboat k performing a route
    def check_fuel_and_time(k, route, new_task, start_time):
        b = tugboat_base[k]
        dest_node = num_tasks + abs(b)
        
        # Calculate current route fuel
        total_fuel = 0.0
        curr_time = 0.0
        prev_node = b
        
        # Check existing route
        temp_route = route + [new_task]
        for i, node in enumerate(temp_route):
            # Travel to node
            travel_key = f"{prev_node}_{node}"
            t_travel = time_matrix.get(travel_key, 9999)
            total_fuel += t_travel * beta[k] * tug_hp[k]
            
            # Service at node
            total_fuel += duration[node-1] * alpha[k] * tug_hp[k]
            prev_node = node
            
        # Return to base
        return_key = f"{prev_node}_{dest_node}"
        t_return = time_matrix.get(return_key, 9999)
        total_fuel += t_return * beta[k] * tug_hp[k]
        
        # Time check for return
        if start_time + duration[new_task-1] + t_return > planning_horizon:
            return False
            
        return total_fuel <= fuel_cap[k]

    # 2. Track Base Capacity
    base_usage = {}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b = tugboat_base[k]
            base_usage[b] = base_usage.get(b, 0) + 1

    # 3. Try to assign tasks (Prioritizing those requiring multiple tugboats)
    # Sort tasks by horsepower requirement (descending)
    unassigned_tasks.sort(key=lambda x: hp_req[x-1], reverse=True)

    for task_id in unassigned_tasks:
        min_hp = hp_req[task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        
        # Find potential tugboats that can reach this task in time
        potential_tugs = []
        for k in range(num_tugboats):
            b = tugboat_base[k]
            route = current_sol.routes[k]
            
            # Base capacity check if tugboat is currently idle
            if len(route) == 0:
                if base_usage.get(b, 0) >= base_caps[abs(b)-1]:
                    continue
            
            # Calculate arrival time
            if len(route) == 0:
                arrival = time_matrix.get(f"{b}_{task_id}", 9999)
            else:
                last_task = route[-1]
                arrival = current_sol.task_start_times[last_task] + duration[last_task-1] + time_matrix.get(f"{last_task}_{task_id}", 9999)
            
            start_t = max(arrival, tw_lower[task_id-1])
            
            if start_t <= tw_upper[task_id-1]:
                # Check fuel and planning horizon
                if check_fuel_and_time(k, route, task_id, start_t):
                    potential_tugs.append((k, start_t))
        
        # Greedy selection to satisfy HP
        if not potential_tugs:
            continue
            
        # Sort by start_time then horsepower (prefer higher HP tugs to use fewer vessels)
        potential_tugs.sort(key=lambda x: (x[1], -tug_hp[x[0]]))
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for k, t_start in potential_tugs:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_start = max(latest_start, t_start)
            
            if current_hp >= min_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Final feasibility check for the group
        if current_hp >= min_hp and len(selected_tugs) <= max_tugs:
            # Check if all selected tugboats can actually start at the 'latest_start' (synchronized start)
            can_all_start = True
            for k in selected_tugs:
                # Re-verify fuel/time with the synchronized start time
                if not check_fuel_and_time(k, current_sol.routes[k], task_id, latest_start):
                    can_all_start = False
                    break
            
            if can_all_start:
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_start), algorithm_data

    return None, algorithm_data
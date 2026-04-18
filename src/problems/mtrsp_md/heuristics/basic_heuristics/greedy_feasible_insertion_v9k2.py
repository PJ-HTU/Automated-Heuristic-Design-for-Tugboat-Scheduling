import math

def greedy_feasible_insertion_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Greedy Insertion heuristic that prioritizes feasibility.
    Checks Time Windows, Fuel Capacity, Base Capacity, and Horsepower requirements.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    base_caps = problem_state['base_capacity']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']

    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Base Usage (C7/C8: Base Capacity)
    base_usage = {b_id: 0 for b_id in range(-num_bases, 0)}
    for k, route in enumerate(current_sol.routes):
        if route:
            home_base = tug_base_map[k]
            base_usage[home_base] += 1

    # 4. Helper: Calculate fuel for a potential route
    def check_fuel_and_time(tug_id, task_id, start_time):
        """Checks if adding task_id to tug_id's route is feasible for fuel and time."""
        route = current_sol.routes[tug_id]
        home_base = tug_base_map[tug_id]
        dest_node = num_tasks + abs(home_base)
        
        # Calculate current route fuel and time
        curr_time = 0
        curr_fuel = 0
        prev_node = home_base
        
        # Simulate entire route including the new task
        simulated_route = route + [task_id]
        for node in simulated_route:
            # Travel to node
            travel_key = f"{prev_node}_{node}"
            if travel_key not in time_matrix: return False, 0
            t_travel = time_matrix[travel_key]
            curr_fuel += t_travel * tug_beta[tug_id] * tug_hp[tug_id]
            
            # Arrive at node: Task Service
            arrival_time = max(curr_time + t_travel, problem_state['task_time_window_lower'][node-1])
            if arrival_time > problem_state['task_time_window_upper'][node-1]: return False, 0
            
            service_t = problem_state['task_service_time'][node-1]
            curr_fuel += service_t * tug_alpha[tug_id] * tug_hp[tug_id]
            curr_time = arrival_time + service_t
            prev_node = node
            
        # Return to base
        return_key = f"{prev_node}_{dest_node}"
        if return_key not in time_matrix: return False, 0
        t_return = time_matrix[return_key]
        curr_fuel += t_return * tug_beta[tug_id] * tug_hp[tug_id]
        curr_time += t_return
        
        # Constraints C11 (Horizon) and C14 (Fuel)
        if curr_time > planning_horizon: return False, 0
        if curr_fuel > tug_fuel_cap[tug_id]: return False, 0
        
        return True, arrival_time

    # 5. Greedy Selection: Find a task and a set of tugboats
    # Sort tasks by tightness of time window or urgency
    unserved_tasks.sort(key=lambda x: problem_state['task_time_window_upper'][x-1])

    from AppendTaskOperator import AppendTaskOperator

    for task_id in unserved_tasks:
        min_hp_needed = task_min_hp[task_id - 1]
        max_allowed_tugs = task_max_tugs[task_id - 1]
        
        # Group available tugboats by base
        potential_tugs = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            
            # If route is empty, check base capacity
            if not current_sol.routes[k]:
                if base_usage[home_base] >= base_caps[abs(home_base)-1]:
                    continue
            
            # Check if this tugboat can reach this task feasibly
            is_feasible, arrival_t = check_fuel_and_time(k, task_id, 0)
            if is_feasible:
                potential_tugs.append((k, arrival_t))
        
        # Sort potential tugboats by arrival time to minimize idle time
        potential_tugs.sort(key=lambda x: x[1])
        
        # Try to form a team for the task
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        
        for k, arr_t in potential_tugs:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_arrival = max(latest_arrival, arr_t)
            
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_allowed_tugs:
                    # Valid team found! 
                    # Re-verify all tugs in team can actually start at 'latest_arrival'
                    # (Required for collaborative tasks to start simultaneously)
                    all_ok = True
                    for tug_k in selected_tugs:
                        ok, _ = check_fuel_and_time(tug_k, task_id, latest_arrival)
                        if not ok:
                            all_ok = False
                            break
                    
                    if all_ok:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_arrival
                        ), algorithm_data
                break # Cannot satisfy HP with this starting tug without exceeding max_tugs
                
    return None, algorithm_data
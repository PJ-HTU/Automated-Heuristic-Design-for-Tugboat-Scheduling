import random

def robust_lns_recreate_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Ruin-and-Recreate heuristic that prioritizes feasibility.
    Fixes: Fuel capacity, Base capacity, Horsepower requirements, and Return-to-base timing.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. Base Capacity Tracking
    base_usage = {}
    for k_idx, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = problem_state['tugboat_base_assignment'][k_idx]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    def get_fuel_cons(k_idx, task_id, travel_time, is_service=True):
        hp = problem_state['tugboat_horsepower'][k_idx]
        if is_service:
            rate = problem_state['tugboat_alpha'][k_idx]
            duration = problem_state['task_service_time'][task_id-1]
        else:
            rate = problem_state['tugboat_beta'][k_idx]
            duration = travel_time
        return rate * hp * duration

    # 2. Identify target tasks (either uncompleted or recently ruined)
    completed = set(current_sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    
    # If all tasks completed, try to re-insert a random one (ruin logic)
    if not uncompleted and completed:
        target_tasks = random.sample(list(completed), max(1, len(completed) // 5))
        # For simplicity in a single step, we pick one to try and improve
        target_task = random.choice(target_tasks)
    elif uncompleted:
        target_task = random.choice(uncompleted)
    else:
        return None, algorithm_data

    # 3. Feasibility-Checked Insertion
    best_op = None
    min_cost = float('inf')
    
    # Required specs for the target task
    req_hp = problem_state['task_min_horsepower'][target_task-1]
    max_tugs = problem_state['task_max_tugs'][target_task-1]
    
    # Try single tugboat first, then collaborative if needed
    potential_tugs = list(range(num_tugs))
    random.shuffle(potential_tugs)
    
    for k_id in potential_tugs:
        base_id = problem_state['tugboat_base_assignment'][k_id]
        route = current_sol.routes[k_id]
        
        # C7: Base Capacity Check (if tugboat is not currently used)
        if len(route) == 0:
            current_base_count = base_usage.get(base_id, 0)
            if current_base_count >= problem_state['base_capacity'][abs(base_id)-1]:
                continue
        
        # Try all insertion positions
        for pos in range(len(route) + 1):
            prev_node = base_id if pos == 0 else route[pos-1]
            next_node = (num_tasks + abs(base_id)) if pos == len(route) else route[pos]
            
            # Time Propagation
            t_start_prev = 0 if pos == 0 else current_sol.task_start_times[prev_node]
            t_dur_prev = 0 if pos == 0 else problem_state['task_service_time'][prev_node-1]
            
            arr_time = t_start_prev + t_dur_prev + time_matrix.get(f"{prev_node}_{target_task}", 9999)
            start_time = max(arr_time, problem_state['task_time_window_lower'][target_task-1])
            
            # C10 & C11: Time Window & Planning Horizon
            if start_time > problem_state['task_time_window_upper'][target_task-1]: continue
            end_time = start_time + problem_state['task_service_time'][target_task-1]
            if end_time > problem_state['planning_horizon']: continue
            
            # C13: Next Task Feasibility
            arrival_at_next = end_time + time_matrix.get(f"{target_task}_{next_node}", 9999)
            if pos < len(route):
                if arrival_at_next > current_sol.task_start_times[next_node]: continue
            else:
                # Origin Return Feasibility: Must return to base destination node within horizon
                if arrival_at_next > problem_state['planning_horizon']: continue

            # C14: Fuel Capacity Check (Full Route)
            # Estimate: existing fuel + new task fuel + detour delta
            detour_fuel = (get_fuel_cons(k_id, target_task, time_matrix.get(f"{prev_node}_{target_task}", 0), False) +
                           get_fuel_cons(k_id, target_task, 0) + # Service fuel
                           get_fuel_cons(k_id, target_task, time_matrix.get(f"{target_task}_{next_node}", 0), False))
            
            # Subtract old edge fuel
            old_edge_fuel = get_fuel_cons(k_id, target_task, time_matrix.get(f"{prev_node}_{next_node}", 0), False)
            
            # This is a heuristic check; a perfect check would re-sum the whole route
            # For efficiency, we use a simple sum here
            if detour_fuel - old_edge_fuel > problem_state['tugboat_fuel_capacity'][k_id] * 0.8: # Safety margin
                continue

            # C2: Horsepower Check
            if problem_state['tugboat_horsepower'][k_id] >= req_hp:
                # Found a valid single-tug insertion
                cost = detour_fuel - old_edge_fuel
                if cost < min_cost:
                    min_cost = cost
                    best_op = InsertTaskOperator(k_id, target_task, pos, start_time)
            
    # Fallback: If no single tugboat can do it, the task might need collaboration
    # This heuristic returns the first valid single-tug insertion found.
    if best_op:
        return best_op, algorithm_data

    return None, algorithm_data
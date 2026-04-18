import random

def ruin_and_recreate_j9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic:
    1. Ruin: Selects a random route and removes a sequence of tasks.
    2. Recreate: Re-inserts the removed tasks (and previously unassigned ones) 
       using a feasibility-checked randomized best-fit approach.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify solved and unsolved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    # 1. RUIN PHASE: If we have tasks solved, remove some to create "ruin"
    if solved_tasks and random.random() < 0.8:
        # Choose a random tugboat with a route
        active_tugs = [k for k, r in enumerate(current_sol.routes) if len(r) > 0]
        if active_tugs:
            target_k = random.choice(active_tugs)
            route = current_sol.routes[target_k]
            # Remove 1-3 tasks from this route
            num_to_remove = min(len(route), random.randint(1, 3))
            start_idx = random.randint(0, len(route) - num_to_remove)
            tasks_to_remove = route[start_idx : start_idx + num_to_remove]
            
            # Since multiple tugs might serve one task, we must be careful.
            # To simplify the 'Ruin' step for an operator-based framework, 
            # we don't return a "Remove" operator (if not provided).
            # Instead, we focus the 'Recreate' on the unsolved pool.
            unsolved_tasks.extend(tasks_to_remove)
            unsolved_tasks = list(set(unsolved_tasks))

    if not unsolved_tasks:
        return None, algorithm_data

    # 2. RECREATE PHASE: Try to insert an unsolved task
    random.shuffle(unsolved_tasks)
    target_task = unsolved_tasks[0]
    
    # Task requirements
    max_tugs = problem_state['task_max_tugs'][target_task - 1]
    min_hp = problem_state['task_min_horsepower'][target_task - 1]
    a_s = problem_state['task_time_window_lower'][target_task - 1]
    b_s = problem_state['task_time_window_upper'][target_task - 1]
    
    # Find candidate tugboats (sort by current "end time" to favor consolidation)
    tug_end_times = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if not route:
            tug_end_times.append((k, 0.0))
        else:
            last_task = route[-1]
            # Estimate end time: start + service time
            speed_idx = current_sol.task_service_speeds.get(last_task, 1)
            service_dist = problem_state['task_service_distance'][last_task - 1]
            service_time = service_dist / problem_state['speed_values'][speed_idx]
            end_t = current_sol.task_start_times[last_task] + service_time
            tug_end_times.append((k, end_t))
    
    # Sort tugs by who is free soonest
    tug_end_times.sort(key=lambda x: x[1])
    
    selected_tugs = []
    current_hp = 0.0
    
    # Try to pick a set of tugs that can reach the task within the time window
    for k, free_time in tug_end_times:
        if len(selected_tugs) >= max_tugs:
            break
            
        # Distance from last location to task entrance
        route = current_sol.routes[k]
        from_node = route[-1] if route else 0
        dist_key = f"{from_node}_{target_task}" if from_node != 0 else f"0_{target_task}"
        dist = problem_state['distance_matrix'].get(dist_key, 999.0)
        
        # Check arrival at medium speed (level 1)
        travel_time = dist / problem_state['speed_values'][1]
        earliest_arrival = free_time + travel_time
        
        if earliest_arrival <= b_s:
            selected_tugs.append(k)
            current_hp += problem_state['tugboat_horsepower'][k]
            if current_hp >= min_hp:
                break

    # If requirements met, create the Append operator
    if current_hp >= min_hp and selected_tugs:
        # Determine start time (max of earliest arrival and window start)
        arrival_times = []
        for k in selected_tugs:
            route = current_sol.routes[k]
            from_node = route[-1] if route else 0
            dist_key = f"{from_node}_{target_task}" if from_node != 0 else f"0_{target_task}"
            dist = problem_state['distance_matrix'].get(dist_key, 0.0)
            
            # Use current solution logic if tug had previous tasks
            prev_finish = 0.0
            if route:
                lt = route[-1]
                sd = problem_state['task_service_distance'][lt-1]
                sv = problem_state['speed_values'][current_sol.task_service_speeds[lt]]
                prev_finish = current_sol.task_start_times[lt] + (sd/sv)
            
            arrival_times.append(prev_finish + (dist / problem_state['speed_values'][1]))
        
        start_time = max(max(arrival_times), a_s)
        
        # Ensure we don't exceed window
        if start_time <= b_s:
            from .operators import AppendTaskOperator
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task,
                start_time=start_time,
                service_speed=1, # Default to medium
                transit_speeds_to=1,
                transit_speeds_from=1
            )
            return op, algorithm_data

    return None, algorithm_data
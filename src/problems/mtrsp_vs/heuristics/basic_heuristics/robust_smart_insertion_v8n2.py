import random

def robust_smart_insertion_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A feasibility-focused heuristic that performs a smart insertion. 
    It calculates arrival times based on previous tasks and ensures 
    Horsepower and Time Window constraints are met before returning an operator.
    """
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    v_med = speed_values[1] # Use medium speed for feasibility balance

    # Identify unsolved tasks
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # Shuffle to explore different parts of the search space
    random.shuffle(unsolved_tasks)

    for task_id in unsolved_tasks:
        hp_needed = task_hp_req[task_id - 1]
        max_tugs_allowed = task_max_tugs[task_id - 1]
        
        # 1. Find a set of tugboats that can satisfy the HP requirement
        # We sort tugboats by current availability (end of route time)
        tug_end_times = []
        for k in range(num_tugs):
            route = sol.routes[k]
            if not route:
                tug_end_times.append((k, 0.0, -1)) # Tug ID, Ready Time, Last Task
            else:
                last_task = route[-1]
                finish_time = sol.task_start_times[last_task] + (problem_state['task_service_distance'][last_task-1] / v_med)
                tug_end_times.append((k, finish_time, last_task))
        
        # Sort tugboats by earliest ready time
        tug_end_times.sort(key=lambda x: x[1])
        
        selected_tugs = []
        current_hp = 0.0
        
        for k, ready_time, last_task in tug_end_times:
            # Calculate arrival time at new task_id
            from_node = "0" if last_task == -1 else str(last_task)
            dist_key = f"{from_node}_{task_id}"
            transit_dist = dist_matrix.get(dist_key, 999.0)
            arrival_time = ready_time + (transit_dist / v_med)
            
            # If the tug can reach the task before its time window closes
            if arrival_time <= task_tw_upper[task_id - 1]:
                selected_tugs.append((k, arrival_time))
                current_hp += tug_hp[k]
            
            if current_hp >= hp_needed and len(selected_tugs) <= max_tugs_allowed:
                break
        
        # 2. If we found a valid group of tugboats
        if current_hp >= hp_needed and 0 < len(selected_tugs) <= max_tugs_allowed:
            # The task start time is the maximum of (all arrivals, task window lower)
            actual_start = max(max(t[1] for t in selected_tugs), task_tw_lower[task_id - 1])
            
            # Final check: does the start time still respect the upper bound?
            if actual_start <= task_tw_upper[task_id - 1]:
                t_ids = [t[0] for t in selected_tugs]
                
                # We use AppendTaskOperator as it is safer for building routes from scratch
                # and handles multi-tug coordination internally
                try:
                    op = AppendTaskOperator(
                        tugboat_ids=t_ids,
                        task_id=task_id,
                        start_time=float(actual_start),
                        service_speed=1, # Medium
                        transit_speeds_to=[1] * len(t_ids),
                        transit_speeds_from=[1] * len(t_ids)
                    )
                    return op, algorithm_data
                except Exception:
                    continue # Try next task if operator logic fails

    # 3. Ruin strategy if no insertion is possible (to shake up the solution)
    if solved_tasks:
        target_task = random.choice(list(solved_tasks))
        # We don't have a 'Remove' operator, so we use a very late start time 
        # or different speed on an existing task via Insert to 'nudge' the solution.
        # But per instructions, simply returning None is safer than returning an invalid op.
        return None, algorithm_data

    return None, algorithm_data
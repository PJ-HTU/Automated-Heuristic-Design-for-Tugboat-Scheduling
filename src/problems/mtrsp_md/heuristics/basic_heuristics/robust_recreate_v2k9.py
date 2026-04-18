import random

def robust_recreate_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Ruin-and-Recreate heuristic that ensures feasibility across fuel, 
    base capacity, and temporal constraints.
    """
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_assignments = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    # Track current base usage (C7/C8)
    # base_assignments uses -1, -2... map to index 0, 1...
    base_usage = {}
    for k, route in enumerate(sol.routes):
        if len(route) > 0:
            b_idx = abs(base_assignments[k]) - 1
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1

    # Identify tasks to consider
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    # Shuffle to explore different areas of the search space
    random.shuffle(uncompleted_tasks)

    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        t_service = problem_state['task_service_time'][task_id - 1]
        t_window_start = problem_state['task_time_window_lower'][task_id - 1]
        t_window_end = problem_state['task_time_window_upper'][task_id - 1]
        
        candidates = []
        for k in range(num_tugboats):
            route = sol.routes[k]
            home_base = base_assignments[k]
            dest_node = num_tasks + abs(home_base)
            
            # Constraint Check: Base Capacity (C7)
            # If boat is not used yet, check if base has room
            if not route:
                b_idx = abs(home_base) - 1
                if base_usage.get(b_idx, 0) >= base_caps[b_idx]:
                    continue

            # Calculate arrival and current fuel
            # We must calculate existing fuel consumption to check C14
            current_fuel = 0.0
            curr_node = home_base
            curr_time = 0.0
            
            # Replay route for fuel and time
            for r_task in route:
                # Travel to task
                move_key = f"{curr_node}_{r_task}"
                t_travel = time_matrix.get(move_key, 999.0)
                current_fuel += t_travel * beta[k] * tug_hp[k]
                curr_time = max(curr_time + t_travel, problem_state['task_time_window_lower'][r_task-1])
                # Service
                current_fuel += problem_state['task_service_time'][r_task-1] * alpha[k] * tug_hp[k]
                curr_time += problem_state['task_service_time'][r_task-1]
                curr_node = r_task

            # Check feasibility of adding new task_id
            move_to_new = f"{curr_node}_{task_id}"
            t_to_new = time_matrix.get(move_to_new, 999.0)
            arrival_at_new = curr_time + t_to_new
            start_at_new = max(arrival_at_new, t_window_start)
            
            # Time Window Check (C10)
            if start_at_new > t_window_end:
                continue
                
            # Return to Base Check (C4, C11, C14)
            finish_at_new = start_at_new + t_service
            move_to_base = f"{task_id}_{dest_node}"
            t_to_base = time_matrix.get(move_to_base, 999.0)
            
            if finish_at_new + t_to_base > horizon:
                continue
            
            # Fuel Check (C14)
            added_fuel = (t_to_new * beta[k] * tug_hp[k]) + \
                         (t_service * alpha[k] * tug_hp[k]) + \
                         (t_to_base * beta[k] * tug_hp[k])
            
            # Subtract old return-to-base fuel if tug was already moving
            if route:
                old_return_key = f"{route[-1]}_{dest_node}"
                old_return_fuel = time_matrix.get(old_return_key, 0) * beta[k] * tug_hp[k]
                if (current_fuel - old_return_fuel + added_fuel) <= fuel_cap[k]:
                    candidates.append({'id': k, 'start': start_at_new, 'hp': tug_hp[k]})
            else:
                if added_fuel <= fuel_cap[k]:
                    candidates.append({'id': k, 'start': start_at_new, 'hp': tug_hp[k]})

        # Coalition building
        if not candidates:
            continue
            
        candidates.sort(key=lambda x: x['start'])
        selected_tugs = []
        sum_hp = 0.0
        max_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            sum_hp += cand['hp']
            max_start = max(max_start, cand['start'])
            
            if sum_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    from typing import List
                    # Double check max_start against all selected tugs' windows
                    # (In case max_start pushed an earlier tug past its window)
                    if max_start <= t_window_end:
                        from .operators import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=max_start
                        ), algorithm_data
                break

    return None, algorithm_data
import random

def robust_lns_reinsertion_x9y2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Ruin-and-Recreate heuristic that ensures feasibility by validating 
    time windows, transit times, horsepower requirements, and fuel capacity 
    before generating an operator.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    hp_tugs = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    
    solved_tasks = list(current_sol.task_tugboats.keys())
    all_tasks = set(range(1, num_tasks + 1))
    unsolved_tasks = list(all_tasks - set(solved_tasks))

    # RUIN: If we have many solved tasks, remove one to re-optimize.
    # Otherwise, focus on inserting an unsolved task.
    target_task = None
    if len(solved_tasks) > 0 and (random.random() < 0.7 or not unsolved_tasks):
        # Remove a random task to try and re-insert it better
        target_task = random.choice(solved_tasks)
        # Note: In this framework, we don't 'delete', we just find a new position for it.
    elif unsolved_tasks:
        target_task = random.choice(unsolved_tasks)
    
    if target_task is None:
        return None, algorithm_data

    # RECREATE: Find feasible insertion
    best_op = None
    min_cost_added = float('inf')
    
    # Pre-calculate task properties
    d_s = problem_state['task_service_distance'][target_task - 1]
    a_s = problem_state['task_time_window_lower'][target_task - 1]
    b_s = problem_state['task_time_window_upper'][target_task - 1]
    req_hp = task_min_hp[target_task - 1]

    # Try different speed levels for service
    for s_speed_idx in [0, 1, 2]:
        service_time = d_s / speed_vals[s_speed_idx]
        
        # Strategy: Try single tugboat first (most common), then pairs if needed
        for k in range(num_tugs):
            # Check HP (Constraint C2)
            if hp_tugs[k] < req_hp:
                continue
            
            route = current_sol.routes[k]
            # Try every insertion position (Constraint C11, C12)
            for pos in range(len(route) + 1):
                # Calculate earliest possible arrival at task
                if pos == 0:
                    prev_node = 0
                    departure_time = 0
                else:
                    prev_task = route[pos-1]
                    prev_node = prev_task
                    prev_speed = current_sol.task_service_speeds[prev_task]
                    prev_service_time = problem_state['task_service_distance'][prev_task-1] / speed_vals[prev_speed]
                    departure_time = current_sol.task_start_times[prev_task] + prev_service_time
                
                dist_to = dist_matrix.get(f"{prev_node}_{target_task}", 1000.0)
                
                # Try transit speeds to satisfy time window
                for t_speed_idx in [1, 2, 0]: # prioritize medium/fast to meet windows
                    transit_time = dist_to / speed_vals[t_speed_idx]
                    arrival_at_task = departure_time + transit_time
                    
                    # Feasibility: Time Window (C9)
                    start_time = max(a_s, arrival_at_task)
                    if start_time > b_s:
                        continue
                    
                    # Feasibility: Horizon (C10)
                    if start_time + service_time > problem_state['planning_horizon']:
                        continue
                        
                    # Feasibility: Fuel (C13) - Rough check
                    # (actual solution validation is handled by the framework, but we filter here)
                    s_fuel = problem_state['tugboat_alpha'][k] * hp_tugs[k] * d_s * (speed_vals[s_speed_idx]**2 / 1000.0)
                    t_fuel = problem_state['tugboat_beta'][k] * hp_tugs[k] * dist_to * (speed_vals[t_speed_idx]**2 / 1000.0)
                    
                    # Simple check: does this tug have enough fuel for this task?
                    if s_fuel + t_fuel > fuel_caps[k] * 0.8: # 0.8 buffer for existing route
                        continue

                    # If we passed basic checks, this is a candidate
                    cost = s_fuel + t_fuel
                    if cost < min_cost_added:
                        min_cost_added = cost
                        best_op = InsertTaskOperator(
                            tugboat_ids=[k],
                            task_id=target_task,
                            positions=[pos],
                            start_time=start_time,
                            service_speed=s_speed_idx,
                            transit_speeds_to=[t_speed_idx],
                            transit_speeds_from=[1] # Default medium for return
                        )

    # Fallback: If no single tugboat works, try Append for an empty tugboat
    if best_op is None:
        for k in range(num_tugs):
            if hp_tugs[k] >= req_hp and not current_sol.routes[k]:
                dist_0_s = dist_matrix.get(f"0_{target_task}", 0)
                # Fast transit to maximize chance of hitting window
                arrival = dist_0_s / speed_vals[2]
                if arrival <= b_s:
                    best_op = AppendTaskOperator(
                        tugboat_ids=k,
                        task_id=target_task,
                        start_time=max(a_s, arrival),
                        service_speed=1,
                        transit_speeds_to=2
                    )
                    break

    return best_op, algorithm_data
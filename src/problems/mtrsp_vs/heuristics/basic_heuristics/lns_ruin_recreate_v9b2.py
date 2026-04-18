import random

def lns_ruin_recreate_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Large Neighborhood Search (LNS) Ruin-and-Recreate strategy.
    Randomly removes a portion of tasks and attempts to reinsert them 
    along with previously unassigned tasks to find better global configurations.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    
    # 1. Identify assigned and unassigned tasks
    assigned_tasks = list(current_sol.task_tugboats.keys())
    all_tasks = list(range(1, num_tasks + 1))
    
    # Ruin phase: If we have assigned tasks, remove a random subset (approx 20%)
    ruin_count = max(1, int(len(assigned_tasks) * 0.2)) if assigned_tasks else 0
    tasks_to_remove = random.sample(assigned_tasks, ruin_count) if assigned_tasks else []
    
    # Tasks to potentially insert
    unassigned_tasks = [t for t in all_tasks if t not in assigned_tasks or t in tasks_to_remove]
    random.shuffle(unassigned_tasks) # Randomize order to explore different search spaces

    # 2. Select a target task to try and insert (Recreate)
    # We focus on one task at a time to return a single Operator as per framework requirements
    target_task = None
    for t in unassigned_tasks:
        if t not in current_sol.task_tugboats or t in tasks_to_remove:
            target_task = t
            break
            
    if target_task is None:
        return None, algorithm_data

    # 3. Best-Fit Recreation Logic
    # Find a tugboat (or set of tugboats) that can take this task
    best_op = None
    min_fuel_increase = float('inf')
    
    # Parameters for the task
    min_hp_req = problem_state['task_min_horsepower'][target_task-1]
    max_tugs_allowed = problem_state['task_max_tugs'][target_task-1]
    tw_low = problem_state['task_time_window_lower'][target_task-1]
    tw_high = problem_state['task_time_window_upper'][target_task-1]
    dist_s = problem_state['task_service_distance'][target_task-1]

    # Try different tugboat combinations (simplified: try single tugboats first)
    # Expert logic: In LNS, we often try to insert into the "best" available slot
    for k in range(problem_state['num_tugboats']):
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k < min_hp_req:
            continue # Needs more than one tug boat, skip for this basic recreate step
            
        route_k = current_sol.routes[k]
        # Try all insertion positions in route k
        for pos in range(len(route_k) + 1):
            # Speed level optimization: try medium speed (1) as a baseline
            service_speed_idx = 1 
            v_s = problem_state['speed_values'][service_speed_idx]
            
            # Estimate start time based on previous task in route
            if pos == 0:
                prev_node_key = f'0_{target_task}'
                ready_time = problem_state['distance_matrix'].get(prev_node_key, 0) / v_s
            else:
                prev_task = route_k[pos-1]
                prev_end = current_sol.task_start_times[prev_task] + (problem_state['task_service_distance'][prev_task-1] / v_s)
                transit_key = f'{prev_task}_{target_task}'
                ready_time = prev_end + (problem_state['distance_matrix'].get(transit_key, 0) / v_s)
            
            start_time = max(ready_time, tw_low)
            
            if start_time <= tw_high:
                # Calculate heuristic fuel cost (Distance * HP * PowerCoeff)
                # This is a proxy for the 'Marginal Fuel Cost' strategy
                power_coeff = problem_state['speed_power_coefficients'][service_speed_idx]
                fuel_est = dist_s * hp_k * power_coeff * problem_state['tugboat_alpha'][k]
                
                if fuel_est < min_fuel_increase:
                    min_fuel_increase = fuel_est
                    from InsertTaskOperator import InsertTaskOperator
                    best_op = InsertTaskOperator(
                        tugboat_ids=[k],
                        task_id=target_task,
                        positions=[pos],
                        start_time=start_time,
                        service_speed=service_speed_idx,
                        transit_speeds_to=[1],
                        transit_speeds_from=[1]
                    )

    return best_op, algorithm_data
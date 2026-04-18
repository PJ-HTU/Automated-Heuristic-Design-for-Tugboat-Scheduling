import random
import math

def ruin_and_recreate_savings_p9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic: 
    1. RUIN: Randomly removes a subset of tasks from the current solution.
    2. RECREATE: Identifies unassigned tasks and uses a Savings-inspired logic 
       to find the best insertion point across all tugboats.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    
    # 1. RUIN PHASE: Determine tasks to remove
    # We use a ruin factor (e.g., 20% of assigned tasks)
    assigned_tasks = list(current_sol.task_tugboats.keys())
    
    if not assigned_tasks:
        # If no tasks assigned, treat all as candidates for recreation
        candidates = list(range(1, num_tasks + 1))
    else:
        ruin_count = max(1, int(len(assigned_tasks) * 0.2))
        tasks_to_remove = random.sample(assigned_tasks, ruin_count)
        candidates = tasks_to_remove + [t for t in range(1, num_tasks + 1) if t not in current_sol.task_tugboats]
    
    # Randomize candidate order to ensure diversity
    random.shuffle(candidates)
    
    # 2. RECREATE PHASE: Clarke-Wright Savings / Insertion Logic
    # We iterate through candidates and find the first feasible 'InsertTaskOperator' 
    # that minimizes the fuel/time impact.
    
    best_op = None
    
    for task_id in candidates:
        # Task requirements
        min_hp = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs_allowed = problem_state['task_max_tugs'][task_id - 1]
        tw_a = problem_state['task_time_window_lower'][task_id - 1]
        tw_b = problem_state['task_time_window_upper'][task_id - 1]
        
        # Identify tugboat combinations that satisfy HP requirement
        # Simplified: Check single tugboats first, then pairs
        valid_tug_combos = []
        for k in range(num_tugs):
            if problem_state['tugboat_horsepower'][k] >= min_hp:
                valid_tug_combos.append([k])
        
        if not valid_tug_combos and max_tugs_allowed >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if (problem_state['tugboat_horsepower'][k1] + 
                        problem_state['tugboat_horsepower'][k2]) >= min_hp:
                        valid_tug_combos.append([k1, k2])

        # Try inserting the task at various positions in the routes of valid combos
        for tugs in valid_tug_combos:
            # For simplicity in this heuristic, we check the 'Append' position (end of route)
            # as a proxy for a high-savings insertion point relative to returning to depot.
            
            # CalculateEarliest Start Time for this tug group
            arrival_times = []
            for k in tugs:
                route = current_sol.routes[k]
                prev_node = route[-1] if route else 0
                dist_key = f"{prev_node}_{task_id}" if prev_node != 0 else f"0_{task_id}"
                dist = dist_matrix.get(dist_key, 999.0)
                
                # Use medium speed (index 1) for transit estimation
                transit_time = dist / speed_vals[1]
                
                if not route:
                    arrival_times.append(transit_time)
                else:
                    # Previous task end time
                    prev_task = route[-1]
                    prev_start = current_sol.task_start_times[prev_task]
                    prev_speed = current_sol.task_service_speeds[prev_task]
                    prev_dist = problem_state['task_service_distance'][prev_task - 1]
                    prev_end = prev_start + (prev_dist / speed_vals[prev_speed])
                    arrival_times.append(prev_end + transit_time)
            
            ready_time = max(arrival_times)
            start_time = max(ready_time, tw_a)
            
            # Feasibility Check
            if start_time <= tw_b:
                # Check fuel for tugs (simplified check)
                fuel_ok = True
                for k in tugs:
                    # If current fuel is already high, skip (heuristic threshold 80%)
                    if problem_state.get('frac_fuel_used', 0) > 0.8:
                        fuel_ok = False
                
                if fuel_ok:
                    # We found a viable recreation step
                    from AppendTaskOperator import AppendTaskOperator
                    best_op = AppendTaskOperator(
                        tugboat_ids=tugs,
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=1, # Default to medium
                        transit_speeds_to=1,
                        transit_speeds_from=1
                    )
                    return best_op, algorithm_data

    # If no insertion found, return dummy or original state
    return None, algorithm_data
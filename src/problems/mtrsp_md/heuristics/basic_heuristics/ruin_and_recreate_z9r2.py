import random

def ruin_and_recreate_z9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate (Large Neighborhood Search) heuristic.
    Randomly removes a subset of tasks and attempts to re-insert them into the best positions
    across the entire fleet, respecting multi-base and horsepower constraints.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. Ruin Phase: Select tasks to remove
    # If no tasks are assigned, we act like a constructive greedy to get started
    assigned_tasks = list(current_sol.task_tugboats.keys())
    
    if not assigned_tasks:
        # Recreate phase for unassigned tasks
        unassigned = [i for i in range(1, num_tasks + 1)]
        target_task = random.choice(unassigned)
    else:
        # Ruin: remove 1-3 tasks randomly to create a "hole" in the schedule
        num_to_remove = min(len(assigned_tasks), random.randint(1, 3))
        tasks_to_remove = random.sample(assigned_tasks, num_to_remove)
        
        # In a real LNS, we'd modify the solution here. 
        # In this operator-based framework, we select one unassigned or ruined task to (re)insert.
        target_task = random.choice(tasks_to_remove)
    
    # 2. Recreate Phase: Find the best insertion point for target_task
    # We look for a tugboat (or set of tugboats) that can satisfy the horsepower
    best_op = None
    min_added_fuel = float('inf')
    
    # Identify tugboats that could potentially serve this task
    req_hp = problem_state['task_min_horsepower'][target_task - 1]
    max_tugs = problem_state['task_max_tugs'][target_task - 1]
    tw_low = problem_state['task_time_window_lower'][target_task - 1]
    tw_high = problem_state['task_time_window_upper'][target_task - 1]
    dur = problem_state['task_service_time'][target_task - 1]

    # Simple logic: Try to assign to the most efficient tugboat first
    # Sort tugboats by beta (travel fuel rate)
    tug_indices = sorted(range(num_tugboats), key=lambda x: problem_state['tugboat_beta'][x])
    
    for k in tug_indices:
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k < req_hp: continue # Simplified: looking for single tugboat fit for diversity
        
        route = current_sol.routes[k]
        home_base = current_sol.tugboat_base_assignment[k]
        
        # Test every insertion position in the route
        for pos in range(len(route) + 1):
            # Calculate arrival time
            prev_node = home_base if pos == 0 else route[pos-1]
            travel_key = f"{prev_node}_{target_task}"
            
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            
            # Earliest possible start
            if pos == 0:
                arrival_time = travel_time
            else:
                prev_start = current_sol.task_start_times[route[pos-1]]
                arrival_time = prev_start + problem_state['task_service_time'][route[pos-1]-1] + travel_time
            
            start_time = max(arrival_time, tw_low)
            
            if start_time <= tw_high:
                # Check next node link
                next_node = (num_tasks + abs(home_base)) if pos == len(route) else route[pos]
                return_key = f"{target_task}_{next_node}"
                
                if return_key in time_matrix:
                    # Heuristic cost: travel to task + travel from task
                    cost = (time_matrix[travel_key] + time_matrix[return_key]) * problem_state['tugboat_beta'][k] * hp_k
                    
                    if cost < min_added_fuel:
                        min_added_fuel = cost
                        best_op = InsertTaskOperator(tugboat_ids=k, task_id=target_task, positions=pos, start_time=start_time)
    
    # Fallback: if no insertion found, return a dummy or random append (should rarely happen with large M)
    if not best_op:
        # Try to just append to any valid tugboat
        for k in range(num_tugboats):
            if problem_state['tugboat_horsepower'][k] >= req_hp:
                best_op = AppendTaskOperator(tugboat_ids=k, task_id=target_task, start_time=tw_low)
                break

    return best_op, algorithm_data
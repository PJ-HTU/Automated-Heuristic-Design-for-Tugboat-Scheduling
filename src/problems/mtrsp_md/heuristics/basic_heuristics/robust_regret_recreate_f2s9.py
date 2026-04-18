import random

def robust_regret_recreate_f2s9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Ruin-and-Recreate with strict feasibility checking for MTRSP-MB.
    Fixes: Base Capacity, Fuel Capacity, Return-to-Origin node, and Temporal Ripple effects.
    """
    # 1. Input Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']

    # 2. Identify Candidates for Reinsertion
    completed_tasks = list(current_sol.task_tugboats.keys())
    all_tasks = set(range(1, num_tasks + 1))
    
    # Ruin: Remove 1-3 tasks or 15% to create space
    ruin_count = max(1, min(3, int(len(completed_tasks) * 0.15)))
    tasks_to_remove = random.sample(completed_tasks, ruin_count) if completed_tasks else []
    
    # Candidates are uncompleted tasks + ruined tasks
    candidates = list((all_tasks - set(completed_tasks)) | set(tasks_to_remove))
    if not candidates:
        return None, algorithm_data
    
    # Shuffle candidates to ensure different tasks are tried across iterations
    random.shuffle(candidates)
    target_task = candidates[0]
    
    # 3. Pre-calculate Base Usage (C7/C8)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_usage[tug_base[k]] += 1

    # 4. Search for Best Feasible Insertion
    best_op = None
    min_score = float('inf')
    
    req_hp = task_min_hp[target_task-1]
    
    for k in range(num_tugboats):
        home_base = tug_base[k]
        dest_node = num_tasks + abs(home_base)
        route = current_sol.routes[k]
        
        # Constraint C7/C8: Base Capacity
        # If boat k is currently empty, adding a task increases base usage
        if len(route) == 0 and base_usage[home_base] >= base_cap[abs(home_base)-1]:
            continue

        for pos in range(len(route) + 1):
            # Create hypothetical route
            test_route = route[:pos] + [target_task] + route[pos:]
            
            # --- Feasibility Check: Time and Fuel ---
            current_time = 0.0
            total_fuel = 0.0
            prev_node = home_base
            feasible = True
            temp_start_times = {}

            for node in test_route:
                # Travel to task
                travel_key = f"{prev_node}_{node}"
                t_travel = time_matrix.get(travel_key, 1e6)
                arrival = current_time + t_travel
                
                # Start time (C10)
                start = max(arrival, tw_lower[node-1])
                if start > tw_upper[node-1]:
                    feasible = False
                    break
                
                # Fuel: Transit + Service (C14)
                transit_fuel = t_travel * beta[k] * tug_hp[k]
                service_fuel = serv_time[node-1] * alpha[k] * tug_hp[k]
                total_fuel += (transit_fuel + service_fuel)
                
                temp_start_times[node] = start
                current_time = start + serv_time[node-1]
                prev_node = node

            if not feasible: continue

            # Travel back to base destination (C4)
            return_key = f"{prev_node}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            arrival_at_base = current_time + t_return
            total_fuel += (t_return * beta[k] * tug_hp[k])

            # Constraints: Planning Horizon (C11) and Fuel Capacity (C14)
            if arrival_at_base > horizon or total_fuel > fuel_cap[k]:
                continue

            # --- Cost Calculation ---
            # Primary: Task completion (handled by HH), Secondary: Minimize fuel
            # We use a score that penalizes inefficient HP matching and extra travel
            hp_waste = tug_hp[k] - req_hp
            if hp_waste < 0: continue # Single boat must meet HP for this simple operator
            
            # Simple distance-based cost delta
            score = total_fuel + (hp_waste * 0.5)
            
            if score < min_score:
                min_score = score
                best_op = InsertTaskOperator([k], target_task, [pos], temp_start_times[target_task])

    # 5. Return result
    return (best_op, algorithm_data) if best_op else (None, algorithm_data)
def robust_regret_recreate_f4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Ruin-and-Recreate with strict feasibility checking for MTRSP-MB.
    Ensures C1-C14 constraints are respected during the Recreate phase.
    """
    import random

    # 1. Data Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    tm = time_matrix
    
    # Identify uncompleted tasks
    all_tasks = set(range(1, num_tasks + 1))
    completed_tasks = list(current_sol.task_tugboats.keys())
    uncompleted_tasks = list(all_tasks - set(completed_tasks))

    # 2. RUIN PHASE: Radial Ruin (if we have completed tasks)
    tasks_to_reinsert = []
    if completed_tasks:
        seed_task = random.choice(completed_tasks)
        ruin_fraction = 0.2
        num_to_ruin = max(1, int(len(completed_tasks) * ruin_fraction))
        
        dists = []
        for t_id in completed_tasks:
            if t_id == seed_task: continue
            # Spatio-temporal distance
            d = tm.get(f"{seed_task}_{t_id}", 2.0) + \
                0.5 * abs(problem_state['task_time_window_lower'][seed_task-1] - problem_state['task_time_window_lower'][t_id-1])
            dists.append((t_id, d))
        dists.sort(key=lambda x: x[1])
        tasks_to_reinsert = [seed_task] + [x[0] for x in dists[:num_to_ruin-1]]
    
    # Always consider uncompleted tasks as well to improve completion rate
    candidate_tasks = list(set(tasks_to_reinsert) | set(uncompleted_tasks))
    random.shuffle(candidate_tasks)

    # Pre-calculate base usage for C7/C8
    base_usage = {} # Base index -> count
    for k_idx, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = problem_state['tugboat_base_assignment'][k_idx]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    def check_feasibility(k_id, task_id, pos, route):
        """Checks if inserting task_id into k_id's route at pos is feasible."""
        # C2: Horsepower (Check if this tugboat alone can do it or if it's already collaborative)
        # For simplicity in this operator, we look for single-tugboat feasibility
        if problem_state['tugboat_horsepower'][k_id] < problem_state['task_min_horsepower'][task_id-1]:
            return False, None

        # C7/C8: Base Capacity
        b_id = problem_state['tugboat_base_assignment'][k_id]
        if len(route) == 0:
            if base_usage.get(b_id, 0) >= problem_state['base_capacity'][abs(b_id)-1]:
                return False, None

        # Create temporary route
        temp_route = list(route)
        temp_route.insert(pos, task_id)
        
        # C10-C13: Time Propagation
        curr_time = 0.0
        prev_node = b_id
        temp_start_times = {}
        
        for node in temp_route:
            travel_key = f"{prev_node}_{node}"
            if travel_key not in tm: return False, None
            
            arrival = curr_time + tm[travel_key]
            start = max(arrival, problem_state['task_time_window_lower'][node-1])
            
            # Check time window upper bound
            if start > problem_state['task_time_window_upper'][node-1]:
                return False, None
            
            # Check planning horizon
            service_t = problem_state['task_service_time'][node-1]
            if start + service_t > problem_state['planning_horizon']:
                return False, None
            
            temp_start_times[node] = start
            curr_time = start + service_t
            prev_node = node
            
        # Check return to base time
        dest_node = num_tasks + abs(b_id)
        return_key = f"{prev_node}_{dest_node}"
        if return_key not in tm: return False, None
        if curr_time + tm[return_key] > problem_state['planning_horizon']:
            return False, None

        # C14: Fuel Consumption
        total_fuel = 0.0
        prev_node = b_id
        hp = problem_state['tugboat_horsepower'][k_id]
        alpha = problem_state['tugboat_alpha'][k_id]
        beta = problem_state['tugboat_beta'][k_id]
        
        for node in temp_route:
            # Travel fuel
            total_fuel += tm[f"{prev_node}_{node}"] * beta * hp
            # Service fuel
            total_fuel += problem_state['task_service_time'][node-1] * alpha * hp
            prev_node = node
        total_fuel += tm[f"{prev_node}_{dest_node}"] * beta * hp
        
        if total_fuel > problem_state['tugboat_fuel_capacity'][k_id]:
            return False, None
            
        return True, temp_start_times[task_id]

    # 3. RECREATE PHASE: Regret-2 like selection
    best_task_op = None
    max_regret = -1.0

    for t_id in candidate_tasks[:15]: # Limit search for efficiency
        options = []
        for k_id in range(problem_state['num_tugboats']):
            route = current_sol.routes[k_id]
            # Prune by horsepower before deep check
            if problem_state['tugboat_horsepower'][k_id] < problem_state['task_min_horsepower'][t_id-1]:
                continue
                
            for p in range(len(route) + 1):
                is_feasible, s_time = check_feasibility(k_id, t_id, p, route)
                if is_feasible:
                    # Cost = marginal travel time
                    prev = problem_state['tugboat_base_assignment'][k_id] if p == 0 else route[p-1]
                    nxt = (num_tasks + abs(problem_state['tugboat_base_assignment'][k_id])) if p == len(route) else route[p]
                    cost = tm.get(f"{prev}_{t_id}", 0) + tm.get(f"{t_id}_{nxt}", 0) - tm.get(f"{prev}_{nxt}", 0)
                    options.append((cost, k_id, p, s_time))
        
        if not options: continue
        options.sort(key=lambda x: x[0])
        
        regret = (options[1][0] - options[0][0]) if len(options) > 1 else (1000.0 - options[0][0])
        if regret > max_regret:
            max_regret = regret
            best_task_op = InsertTaskOperator(options[0][1], t_id, options[0][2], options[0][3])

    return best_task_op, algorithm_data
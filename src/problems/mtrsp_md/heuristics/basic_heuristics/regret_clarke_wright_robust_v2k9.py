def regret_clarke_wright_robust_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-based Clarke-Wright Savings heuristic with strict feasibility checks.
    Fixes: Base capacity, Fuel limits, Collaborative timing, and Return-to-base constraints.
    """
    import math

    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Pre-calculate Base Usage (C7/C8)
    # Base indices in problem_state are -1, -2...
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if route:
            base_usage[tug_base_map[k]] += 1

    # 3. Identify Unassigned Tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    def get_tugboat_state(k, task_id):
        """Calculates if tugboat k can serve task_id and return home."""
        base_idx = tug_base_map[k]
        home_dest_node = num_tasks + abs(base_idx)
        route = current_sol.routes[k]
        
        # Calculate current time and current fuel used
        curr_time = 0.0
        curr_fuel = 0.0
        prev_node = base_idx
        
        # Re-trace route for fuel/time (Efficiency: could be cached)
        for node in route:
            # Travel to node
            travel_key = f"{prev_node}_{node}"
            t_travel = time_matrix.get(travel_key, 9999.0)
            curr_fuel += beta[k] * tug_hp[k] * t_travel
            curr_time = max(curr_time + t_travel, task_tw_l[node-1])
            # Service at node
            curr_fuel += alpha[k] * tug_hp[k] * task_durations[node-1]
            curr_time += task_durations[node-1]
            prev_node = node
            
        # Check travel to new task
        travel_to_task_key = f"{prev_node}_{task_id}"
        t_to_task = time_matrix.get(travel_to_task_key, 9999.0)
        arrival_at_task = curr_time + t_to_task
        earliest_start = max(arrival_at_task, task_tw_l[task_id-1])
        
        # Check fuel and time for the task + return trip
        service_fuel = alpha[k] * tug_hp[k] * task_durations[task_id-1]
        return_key = f"{task_id}_{home_dest_node}"
        t_return = time_matrix.get(return_key, 9999.0)
        return_fuel = beta[k] * tug_hp[k] * (t_to_task + t_return)
        
        total_fuel_needed = curr_fuel + service_fuel + return_fuel
        finish_time = earliest_start + task_durations[task_id-1] + t_return
        
        # Feasibility checks
        if earliest_start > task_tw_u[task_id-1]: return None
        if finish_time > planning_horizon: return None
        if total_fuel_needed > fuel_cap[k]: return None
        
        # Savings Score
        base_to_task_key = f"{base_idx}_{task_id}"
        base_dist = time_matrix.get(base_to_task_key, 999.0)
        savings = base_dist - t_to_task
        return {'score': savings, 'start': earliest_start, 'k': k}

    # 4. Evaluate Candidates
    candidate_insertions = []
    for task_id in unassigned_tasks:
        valid_tugboats = []
        for k in range(num_tugboats):
            # Check base capacity if tugboat is starting fresh
            if not current_sol.routes[k]:
                if base_usage[tug_base_map[k]] >= base_cap[abs(tug_base_map[k])-1]:
                    continue
            
            state = get_tugboat_state(k, task_id)
            if state:
                valid_tugboats.append(state)
        
        if not valid_tugboats: continue
        
        # Sort by score descending
        valid_tugboats.sort(key=lambda x: x['score'], reverse=True)
        
        # Collaborative Check: Can we satisfy HP and Max Tugs?
        req_hp = task_min_hp[task_id-1]
        max_t = task_max_tugs[task_id-1]
        
        selected_k = []
        current_hp = 0
        latest_arrival = 0
        
        for tug_info in valid_tugboats:
            selected_k.append(tug_info['k'])
            current_hp += tug_hp[tug_info['k']]
            latest_arrival = max(latest_arrival, tug_info['start'])
            
            if current_hp >= req_hp: break
            if len(selected_k) >= max_t: break
            
        if current_hp >= req_hp and len(selected_k) <= max_t:
            # Re-verify latest_arrival doesn't push any tugboat past its window
            feasible_coalition = True
            for k_id in selected_k:
                if latest_arrival > task_tw_u[task_id-1]:
                    feasible_coalition = False; break
            
            if feasible_coalition:
                best_score = sum(t['score'] for t in valid_tugboats if t['k'] in selected_k)
                # Regret calculation (using top score as proxy)
                regret = valid_tugboats[0]['score'] - (valid_tugboats[1]['score'] if len(valid_tugboats) > 1 else -500.0)
                
                candidate_insertions.append({
                    'task_id': task_id,
                    'tugboat_ids': selected_k,
                    'start_time': latest_arrival,
                    'regret': regret
                })

    if not candidate_insertions:
        return None, algorithm_data

    # 5. Select Best Task by Regret
    candidate_insertions.sort(key=lambda x: x['regret'], reverse=True)
    best = candidate_insertions[0]
    
    return AppendTaskOperator(
        tugboat_ids=best['tugboat_ids'],
        task_id=best['task_id'],
        start_time=best['start_time']
    ), algorithm_data
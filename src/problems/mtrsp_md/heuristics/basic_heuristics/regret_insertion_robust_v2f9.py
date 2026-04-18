import math

def regret_insertion_robust_v2f9(problem_state, algorithm_data, **kwargs):
    """
    Improved Regret-2 Insertion heuristic with strict feasibility checks for:
    1. Time Windows (Task and Planning Horizon)
    2. Horsepower Requirements (Coalition building)
    3. Fuel Capacity (including return-to-base travel)
    4. Base Dispatch Capacity (delta_b)
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Pre-calculate Base Usage (Constraint C7)
    # Base indices in problem are -1, -2... base_capacity is 0-indexed.
    base_dispatch_counts = {}
    for k, route in enumerate(current_sol.routes):
        if route:
            b_idx = abs(tug_base_map[k]) - 1
            base_dispatch_counts[b_idx] = base_dispatch_counts.get(b_idx, 0) + 1

    # 3. Identify unassigned tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    task_candidates = []

    for task_id in unassigned_tasks:
        # Evaluate all tugboats for this task
        valid_tugs_for_task = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            b_id = tug_base_map[k]
            b_idx = abs(b_id) - 1
            
            # Check Base Capacity if this is the first task for this tugboat
            if not route and base_dispatch_counts.get(b_idx, 0) >= base_capacity[b_idx]:
                continue
            
            # Time & Connectivity
            last_node = route[-1] if route else b_id
            travel_to_key = f"{last_node}_{task_id}"
            if travel_to_key not in time_matrix: continue
            
            t_travel_to = time_matrix[travel_to_key]
            ready_time = 0
            if route:
                ready_time = current_sol.task_start_times[last_node] + task_durations[last_node-1]
            
            arrival_time = max(task_tw_lower[task_id-1], ready_time + t_travel_to)
            finish_time = arrival_time + task_durations[task_id-1]
            
            # Time Window and Horizon Check
            if arrival_time > task_tw_upper[task_id-1] or finish_time > planning_horizon:
                continue
                
            # Return to Base Check (Constraint C4 & C11)
            dest_node = num_tasks + abs(b_id)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            t_return = time_matrix[return_key]
            if finish_time + t_return > planning_horizon:
                continue

            # Fuel Check (Constraint C14)
            # 1. Fuel already spent
            spent_fuel = 0
            curr_node = b_id
            curr_time = 0
            for r_task in route:
                # Travel to r_task
                tr_key = f"{curr_node}_{r_task}"
                spent_fuel += time_matrix[tr_key] * tug_beta[k] * tug_hp[k]
                # Service at r_task
                spent_fuel += task_durations[r_task-1] * tug_alpha[k] * tug_hp[k]
                curr_node = r_task
            
            # 2. Fuel for this task and return
            added_fuel = (t_travel_to * tug_beta[k] * tug_hp[k] + 
                          task_durations[task_id-1] * tug_alpha[k] * tug_hp[k] +
                          t_return * tug_beta[k] * tug_hp[k])
            
            if spent_fuel + added_fuel > tug_fuel_cap[k]:
                continue

            valid_tugs_for_task.append({
                'tug_id': k,
                'arrival_time': arrival_time,
                'cost': t_travel_to * tug_hp[k],
                'hp': tug_hp[k]
            })

        if not valid_tugs_for_task:
            continue

        # Try to satisfy HP requirement (Constraint C2)
        valid_tugs_for_task.sort(key=lambda x: x['cost'])
        
        selected_tugs = []
        current_hp = 0
        max_arr = 0
        
        for tug_info in valid_tugs_for_task:
            selected_tugs.append(tug_info['tug_id'])
            current_hp += tug_info['hp']
            max_arr = max(max_arr, tug_info['arrival_time'])
            if current_hp >= task_min_hp[task_id-1] and len(selected_tugs) <= task_max_tugs[task_id-1]:
                break
        
        if current_hp < task_min_hp[task_id-1] or len(selected_tugs) > task_max_tugs[task_id-1]:
            continue

        # Regret Calculation
        # Best cost is the sum of costs of selected coalition
        best_cost = sum(t['cost'] for t in valid_tugs_for_task[:len(selected_tugs)])
        
        # Second best: skip the first tug of the best coalition
        second_best_cost = best_cost + 1000.0 # Default penalty
        if len(valid_tugs_for_task) > len(selected_tugs):
            # Simple regret proxy: cost with the next available tug instead of the cheapest
            second_best_cost = best_cost - valid_tugs_for_task[0]['cost'] + valid_tugs_for_task[len(selected_tugs)]['cost']

        task_candidates.append({
            'task_id': task_id,
            'regret': second_best_cost - best_cost,
            'tug_ids': selected_tugs,
            'start_time': max_arr
        })

    if not task_candidates:
        return None, algorithm_data

    # 4. Select task with highest regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best = task_candidates[0]
    
    from collections.abc import Iterable
    tugs_to_assign = best['tug_ids'] if len(best['tug_ids']) > 1 else best['tug_ids'][0]

    return AppendTaskOperator(
        tugboat_ids=tugs_to_assign, 
        task_id=best['task_id'], 
        start_time=best['start_time']
    ), algorithm_data
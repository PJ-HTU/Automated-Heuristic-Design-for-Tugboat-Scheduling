import math

def robust_savings_heuristic_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Clarke-Wright Savings based heuristic that strictly enforces 
    base capacity, fuel limits (including return trip), and horsepower requirements.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_assign = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Helper: Calculate current fuel and end-time for a tugboat
    def get_tugboat_status(tug_id):
        route = current_sol.routes[tug_id]
        base_node = tug_base_assign[tug_id]
        curr_time = 0.0
        curr_fuel = 0.0
        curr_loc = base_node
        
        for task in route:
            # Travel to task
            travel_key = f"{curr_loc}_{task}"
            travel_time = time_matrix.get(travel_key, 0)
            arr_time = curr_time + travel_time
            start_time = max(arr_time, task_tw_lower[task-1])
            
            # Fuel: Travel + Service
            curr_fuel += travel_time * tug_beta[tug_id] * tug_hp[tug_id]
            curr_fuel += task_service_time[task-1] * tug_alpha[tug_id] * tug_hp[tug_id]
            
            curr_time = start_time + task_service_time[task-1]
            curr_loc = task
            
        return curr_loc, curr_time, curr_fuel

    # 3. Identify Unscheduled Tasks
    scheduled_tasks = set(current_sol.task_tugboats.keys())
    unscheduled_tasks = [i for i in range(1, num_tasks + 1) if i not in scheduled_tasks]
    if not unscheduled_tasks:
        return None, algorithm_data

    # 4. Check Base Capacity Usage
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_usage[tug_base_assign[k]] += 1

    # 5. Try assigning tasks (Greedy with Feasibility Check)
    # We prioritize tasks with tighter time windows
    unscheduled_tasks.sort(key=lambda x: task_tw_lower[x-1])

    for task_id in unscheduled_tasks:
        required_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        potential_tugs = []
        
        for k in range(num_tugboats):
            base_node = tug_base_assign[k]
            dest_node = num_tasks + abs(base_node)
            
            # Check base capacity if tugboat is currently idle
            if len(current_sol.routes[k]) == 0 and base_usage[base_node] >= base_capacity[abs(base_node)-1]:
                continue
                
            curr_loc, curr_time, curr_fuel = get_tugboat_status(k)
            
            # Check Time Feasibility
            travel_key = f"{curr_loc}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_at_task = curr_time + travel_time
            start_time = max(arrival_at_task, task_tw_lower[task_id-1])
            
            if start_time > task_tw_upper[task_id-1] or (start_time + task_service_time[task_id-1]) > planning_horizon:
                continue
                
            # Check Fuel Feasibility (including return to base after this task)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_dist = time_matrix[return_key]
            fuel_needed = (travel_time * tug_beta[k] * tug_hp[k]) + \
                          (task_service_time[task_id-1] * tug_alpha[k] * tug_hp[k]) + \
                          (return_dist * tug_beta[k] * tug_hp[k])
            
            if curr_fuel + fuel_needed <= tug_fuel_cap[k]:
                potential_tugs.append((k, start_time, tug_hp[k]))

        # Try to find a combination of tugboats to satisfy HP
        if potential_tugs:
            # Sort by HP descending to minimize number of tugboats used
            potential_tugs.sort(key=lambda x: x[2], reverse=True)
            
            selected_tugs = []
            total_hp = 0.0
            latest_start = 0.0
            
            for tug_id, s_time, hp in potential_tugs:
                selected_tugs.append(tug_id)
                total_hp += hp
                latest_start = max(latest_start, s_time)
                
                if total_hp >= required_hp:
                    break
                if len(selected_tugs) >= max_tugs:
                    break
            
            if total_hp >= required_hp:
                # One last check: if we used multiple tugboats, ensure the 'latest_start' 
                # is still valid for all of them (time window feasibility)
                if latest_start <= task_tw_upper[task_id-1]:
                    return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_start), algorithm_data

    return None, algorithm_data
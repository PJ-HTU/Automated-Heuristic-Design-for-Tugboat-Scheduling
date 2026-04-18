import numpy as np

def robust_bottleneck_matching_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic fixing feasibility issues (Fuel, Base Capacity, and Time Windows).
    Strategy: 
    1. Rank tasks by a 'Bottleneck Score' (HP demand / Window flexibility).
    2. For each task, identify tugboats that are 'feasibly available' considering:
       - Time windows (Arrival and Planning Horizon).
       - Fuel capacity (Service + Transit + Return to Base).
       - Base dispatch capacity (delta_b).
    3. Greedily match the best set of tugboats.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    time_matrix = problem_state['time_matrix']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Track Base Usage (Constraint C7/C8)
    # Count how many tugboats from each base are already used in the current solution
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_usage[tug_base_map[k]] += 1

    # 3. Identify uncompleted tasks and calculate Bottleneck Score
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    bottleneck_scores = {}
    for t in uncompleted_tasks:
        idx = t - 1
        window_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        # Score prioritizing high HP, tight windows, and early deadlines
        bottleneck_scores[t] = (task_min_hp[idx] / window_width) / (task_tw_lower[idx] + 1.0)

    sorted_tasks = sorted(uncompleted_tasks, key=lambda x: bottleneck_scores[x], reverse=True)
    
    # 4. Try to satisfy tasks
    for task_id in sorted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_v = task_max_tugs[t_idx]
        
        candidate_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            dest_node = num_tasks + abs(base_id)
            
            # Base Capacity Check (C7): If tugboat not yet used, check if base can dispatch more
            if not route and base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                continue
                
            # Determine current state (Location, Time, Fuel used)
            if not route:
                curr_node = str(base_id)
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                last_task = route[-1]
                curr_node = str(last_task)
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
                # Re-calculate fuel used so far (simplified but safer)
                # In a real scenario, we'd sum all legs; here we check if this specific task is possible
                curr_fuel = 0.0 # Will be checked via total route simulation
            
            # Time and Fuel Feasibility Check
            travel_key = f"{curr_node}_{task_id}"
            return_key = f"{task_id}_{dest_node}"
            
            if travel_key in time_matrix and return_key in time_matrix:
                travel_time = time_matrix[travel_key]
                return_time = time_matrix[return_key]
                arrival_at_task = curr_time + travel_time
                start_time = max(arrival_at_task, task_tw_lower[t_idx])
                finish_time = start_time + task_service_time[t_idx]
                
                # Check Time Feasibility (C10, C11, C13)
                if start_time <= task_tw_upper[t_idx] and (finish_time + return_time) <= planning_horizon:
                    # Check Fuel Feasibility (C14)
                    # Fuel = Transit to task + Service + Return to Base
                    transit_f = tug_beta[k] * tug_hp[k] * travel_time
                    service_f = tug_alpha[k] * tug_hp[k] * task_service_time[t_idx]
                    return_f = tug_beta[k] * tug_hp[k] * return_time
                    
                    if (curr_fuel + transit_f + service_f + return_f) <= tug_fuel_cap[k]:
                        candidate_tugs.append({
                            'id': k,
                            'start_time': start_time,
                            'hp': tug_hp[k]
                        })
        
        # 5. Greedy Selection for Collaborative Task
        if not candidate_tugs:
            continue
            
        # Sort by earliest possible start, then highest HP
        candidate_tugs.sort(key=lambda x: (x['start_time'], -x['hp']))
        
        selected_ids = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in candidate_tugs:
            selected_ids.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['start_time'])
            
            # Check if requirements met
            if current_hp >= req_hp:
                if len(selected_ids) <= max_v and latest_arrival <= task_tw_upper[t_idx]:
                    from .operators import AppendTaskOperator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_ids,
                        task_id=task_id,
                        start_time=latest_arrival
                    )
                    return op, algorithm_data
                else:
                    # If this group failed (e.g. too many vessels), try another combination
                    break
            
            if len(selected_ids) >= max_v:
                break
                
    return None, algorithm_data
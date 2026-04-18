import math

def robust_savings_greedy_f3k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic with Clarke-Wright inspired savings that strictly enforces 
    fuel, time window, base capacity, and return-to-origin constraints.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    task_tw_low = problem_state['task_time_window_lower']
    task_tw_high = problem_state['task_time_window_upper']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    
    time_matrix = problem_state['time_matrix']
    sol = problem_state['current_solution']
    planning_horizon = problem_state.get('planning_horizon', 24.0)
    
    # 2. Pre-calculate current state to enforce constraints
    served_tasks = set(sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    if not unserved_tasks:
        return None, algorithm_data

    # Calculate current fuel used and current time for each tugboat
    tug_current_time = [0.0] * num_tugboats
    tug_current_fuel = [0.0] * num_tugboats
    base_usage = {} # Base ID -> current count of tugboats used
    
    for k in range(num_tugboats):
        route = sol.routes[k]
        home_base = tug_base[k]
        base_usage[home_base] = base_usage.get(home_base, 0)
        
        if not route:
            tug_current_time[k] = 0.0
            tug_current_fuel[k] = 0.0
        else:
            base_usage[home_base] += 1
            # Calculate cumulative time and fuel
            curr_node = home_base
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task_id in route:
                # Travel to task
                travel_key = f"{curr_node}_{task_id}"
                transit_time = time_matrix.get(travel_key, 0.0)
                curr_time += transit_time
                curr_fuel += transit_time * tug_beta[k] * tug_hp[k]
                
                # Service
                start_time = sol.task_start_times[task_id]
                curr_time = start_time + task_service_time[task_id-1]
                curr_fuel += task_service_time[task_id-1] * tug_alpha[k] * tug_hp[k]
                curr_node = task_id
            
            tug_current_time[k] = curr_time
            tug_current_fuel[k] = curr_fuel

    # 3. Evaluate potential assignments
    best_op = None
    max_score = -float('inf')

    for task_id in unserved_tasks:
        needed_hp = task_min_hp[task_id-1]
        max_tugs_allowed = task_max_tugs[task_id-1]
        
        # Find all feasible tugboats for this task
        feasible_tugs_for_task = []
        
        for k in range(num_tugboats):
            home_base = tug_base[k]
            base_dest = num_tasks + abs(home_base)
            
            # Base Capacity Check (if tugboat is starting its first task)
            if not sol.routes[k]:
                if base_usage.get(home_base, 0) >= problem_state['base_capacity'][abs(home_base)-1]:
                    continue
            
            # Time and Connectivity Check
            prev_node = sol.routes[k][-1] if sol.routes[k] else home_base
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            transit_to_task = time_matrix[travel_key]
            arrival_at_task = tug_current_time[k] + transit_to_task
            
            # Earliest possible start considering time window
            possible_start = max(arrival_at_task, task_tw_low[task_id-1])
            
            # Constraint: Must start before window closes
            if possible_start > task_tw_high[task_id-1]: continue
            
            # Constraint: Must finish before planning horizon and return to base
            finish_time = possible_start + task_service_time[task_id-1]
            return_key = f"{task_id}_{base_dest}"
            if return_key not in time_matrix: continue
            
            transit_to_base = time_matrix[return_key]
            if finish_time + transit_to_base > planning_horizon: continue
            
            # Fuel Check: Total route fuel must not exceed capacity
            fuel_to_task = transit_to_task * tug_beta[k] * tug_hp[k]
            fuel_service = task_service_time[task_id-1] * tug_alpha[k] * tug_hp[k]
            fuel_to_base = transit_to_base * tug_beta[k] * tug_hp[k]
            
            total_fuel_needed = tug_current_fuel[k] + fuel_to_task + fuel_service + fuel_to_base
            if total_fuel_needed > tug_fuel_cap[k]: continue
            
            # If all checks pass, tugboat k is a candidate for task_id
            # Score based on "Savings" (distance from base + window tightness)
            dist_saved = time_matrix.get(f"{prev_node}_{base_dest}", 0) - transit_to_task
            score = dist_saved - 0.1 * possible_start 
            feasible_tugs_for_task.append({'id': k, 'start': possible_start, 'score': score, 'hp': tug_hp[k]})

        # Try to form a valid team (single or collaborative)
        if not feasible_tugs_for_task: continue
        
        # Sort candidates by score
        feasible_tugs_for_task.sort(key=lambda x: x['score'], reverse=True)
        
        selected_ids = []
        team_hp = 0.0
        team_start_time = 0.0
        
        for tug_info in feasible_tugs_for_task:
            selected_ids.append(tug_info['id'])
            team_hp += tug_info['hp']
            team_start_time = max(team_start_time, tug_info['start'])
            
            # Check if requirements met
            if team_hp >= needed_hp:
                # Re-verify time window for all selected (since start time shifted to max)
                if team_start_time <= task_tw_high[task_id-1]:
                    # Calculate final score for this task assignment
                    total_score = sum(t['score'] for t in feasible_tugs_for_task if t['id'] in selected_ids)
                    if total_score > max_score:
                        max_score = total_score
                        best_op = AppendTaskOperator(selected_ids, task_id, team_start_time)
                break
            
            if len(selected_ids) >= max_tugs_allowed:
                break

    return best_op, algorithm_data
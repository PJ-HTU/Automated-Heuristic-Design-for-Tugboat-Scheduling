import math

def robust_greedy_collaborative_f4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that ensures feasibility by strictly validating 
    time windows, base capacities, fuel constraints (including return trips), 
    and planning horizons before task assignment.
    """
    
    # 1. Extract instance data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # Identify completed tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Track current state of tugboats and base usage
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tug_base[k] for k in range(num_tugboats)] # Current node (task ID or base origin)
    tugboat_fuel_used = [0.0] * num_tugboats
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    # Reconstruct state precisely
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        if not route:
            continue
            
        base_usage[home_base] += 1
        curr_loc = home_base
        curr_time = 0.0
        
        for task_id in route:
            transit_key = f"{curr_loc}_{task_id}"
            t_transit = time_matrix.get(transit_key, 1e6)
            
            # The start time is already determined in the solution for consistency
            start_time = current_sol.task_start_times[task_id]
            t_service = service_times[task_id-1]
            
            # Fuel: transit to task + service at task
            tugboat_fuel_used[k] += (t_transit * beta[k] * tug_hp[k]) + (t_service * alpha[k] * tug_hp[k])
            curr_time = start_time + t_service
            curr_loc = task_id
            
        tugboat_times[k] = curr_time
        tugboat_locs[k] = curr_loc

    # 3. Sort tasks by urgency (Earliest Start Time) and then by requirement
    uncompleted_tasks.sort(key=lambda t: (tw_lower[t-1], tw_upper[t-1]))

    for task_id in uncompleted_tasks:
        max_needed = task_max_tugs[task_id-1]
        min_hp_needed = task_min_hp[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base[k]
            
            # Constraint check: Base capacity (only if this is the first task for the tugboat)
            if not current_sol.routes[k] and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
                
            # Time feasibility
            transit_key = f"{tugboat_locs[k]}_{task_id}"
            t_transit = time_matrix.get(transit_key, 1e6)
            arrival_time = tugboat_times[k] + t_transit
            
            if arrival_time > tw_upper[task_id-1]:
                continue
                
            start_time = max(arrival_time, tw_lower[task_id-1])
            finish_time = start_time + service_times[task_id-1]
            
            # Return trip feasibility (Time & Fuel)
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            
            if finish_time + t_return > planning_horizon:
                continue
                
            # Fuel validation
            f_transit = t_transit * beta[k] * tug_hp[k]
            f_service = service_times[task_id-1] * alpha[k] * tug_hp[k]
            f_return = t_return * beta[k] * tug_hp[k]
            
            if tugboat_fuel_used[k] + f_transit + f_service + f_return <= fuel_cap[k]:
                # Scoring: prefer tugboats that arrive earlier and have appropriate HP
                score = start_time * 1.0 + (tug_hp[k] / min_hp_needed) * 0.1
                candidates.append((score, k, start_time))
        
        if not candidates:
            continue
            
        candidates.sort()
        
        # 4. Collaborative Assignment Logic
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for _, k, s_time in candidates:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_start = max(latest_start, s_time)
            
            # Check if current selection is feasible as a group
            if current_hp >= min_hp_needed and len(selected_tugs) <= max_needed:
                # Re-verify all selected tugboats can start at the 'latest_start' 
                # (synchronization) and still return home in time
                all_feasible = True
                for sel_k in selected_tugs:
                    home_b = tug_base[sel_k]
                    dest_n = num_tasks + abs(home_b)
                    ret_t = time_matrix.get(f"{task_id}_{dest_n}", 1e6)
                    if latest_start + service_times[task_id-1] + ret_t > planning_horizon:
                        all_feasible = False
                        break
                
                if all_feasible:
                    from typing import List, Dict, Union
                    from copy import deepcopy
                    
                    # Double check the start_time vs window
                    if latest_start <= tw_upper[task_id-1]:
                        from __main__ import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_start
                        ), algorithm_data
            
            if len(selected_tugs) >= max_needed:
                break
                
    return None, algorithm_data
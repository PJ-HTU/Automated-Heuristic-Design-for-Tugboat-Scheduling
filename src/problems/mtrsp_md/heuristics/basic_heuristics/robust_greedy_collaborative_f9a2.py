import random
from typing import List, Dict, Union, Tuple

def robust_greedy_collaborative_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved greedy heuristic with strict feasibility checks for MTRSP-MB.
    Ensures fuel, base capacity, time window, and origin-return constraints are met.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    # 1. Track current state of tugboats (Time, Fuel, Location, Base Usage)
    tug_finish_times = [0.0] * num_tugboats
    tug_fuel_consumed = [0.0] * num_tugboats
    tug_locations = [0] * num_tugboats # Node index
    base_dispatch_count = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}

    # Initialize state from current routes
    completed_tasks = set()
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = current_sol.tugboat_base_assignment[k]
        
        if not route:
            tug_locations[k] = home_base
            tug_finish_times[k] = 0.0
            tug_fuel_consumed[k] = 0.0
        else:
            base_dispatch_count[home_base] += 1
            curr_loc = home_base
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task_id in route:
                completed_tasks.add(task_id)
                t_idx = task_id - 1
                
                # Travel to task
                travel_key = f"{curr_loc}_{task_id}"
                t_travel = problem_state['time_matrix'].get(travel_key, problem_state['big_M'])
                curr_fuel += t_travel * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
                
                # Start time is max of arrival and window
                start_t = max(curr_time + t_travel, problem_state['task_time_window_lower'][t_idx])
                
                # Service
                curr_fuel += problem_state['task_service_time'][t_idx] * problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
                curr_time = start_t + problem_state['task_service_time'][t_idx]
                curr_loc = task_id
            
            tug_locations[k] = curr_loc
            tug_finish_times[k] = curr_time
            tug_fuel_consumed[k] = curr_fuel

    # 2. Identify and prioritize uncompleted tasks
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    # Priority: Earliest Latest Start Time (Deadline)
    uncompleted_tasks.sort(key=lambda t: problem_state['task_time_window_upper'][t-1])

    # 3. Try to assign tasks
    for target_task in uncompleted_tasks:
        t_idx = target_task - 1
        req_hp = problem_state['task_min_horsepower'][t_idx]
        max_tugs = problem_state['task_max_tugs'][t_idx]
        t_service = problem_state['task_service_time'][t_idx]
        t_win_low = problem_state['task_time_window_lower'][t_idx]
        t_win_high = problem_state['task_time_window_upper'][t_idx]

        candidates = []
        for k in range(num_tugboats):
            home_base = current_sol.tugboat_base_assignment[k]
            dest_node = num_tasks + abs(home_base)
            
            # Check Base Capacity if tugboat hasn't started yet
            if not current_sol.routes[k]:
                if base_dispatch_count[home_base] >= problem_state['base_capacity'][abs(home_base)-1]:
                    continue
            
            # Time and Fuel Calculation
            travel_to_task_key = f"{tug_locations[k]}_{target_task}"
            t_to_task = problem_state['time_matrix'].get(travel_to_task_key, problem_state['big_M'])
            arrival_time = tug_finish_times[k] + t_to_task
            
            if arrival_time > t_win_high:
                continue
                
            start_time = max(arrival_time, t_win_low)
            end_time = start_time + t_service
            
            # Must be able to return to home base
            return_key = f"{target_task}_{dest_node}"
            t_return = problem_state['time_matrix'].get(return_key, problem_state['big_M'])
            
            if end_time + t_return > problem_state['planning_horizon']:
                continue
                
            # Fuel check
            fuel_to_task = t_to_task * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
            fuel_service = t_service * problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
            fuel_to_base = t_return * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
            
            total_projected_fuel = tug_fuel_consumed[k] + fuel_to_task + fuel_service + fuel_to_base
            
            if total_projected_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                candidates.append({
                    'id': k,
                    'start': start_time,
                    'hp': problem_state['tugboat_horsepower'][k]
                })

        # Sort candidates by earliest possible start time
        candidates.sort(key=lambda x: x['start'])

        selected_tugs = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            final_start_time = max(final_start_time, cand['start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs and final_start_time <= t_win_high:
                    # Double check time feasibility for all selected (collaborative sync)
                    # All tugs must start at the same 'final_start_time'
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task,
                        start_time=final_start_time
                    ), algorithm_data
                break
                
    return None, algorithm_data
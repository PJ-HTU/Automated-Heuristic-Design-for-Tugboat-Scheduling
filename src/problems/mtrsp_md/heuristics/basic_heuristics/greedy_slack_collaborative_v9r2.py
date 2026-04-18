import math
import random
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on maximizing task completion through a synchronized collaborative assignment 
    strategy, prioritizing tasks with tight time windows and optimizing tugboat 
    selection based on horsepower-to-fuel efficiency.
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
    
    current_sol = problem_state['current_solution']
    
    # Identify completed tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Heuristic Priority: Sort uncompleted tasks by Time Window Urgency and HP Requirement
    # Instance 35 characteristics suggest a need for balancing tight windows and resource-heavy tasks
    uncompleted_tasks.sort(key=lambda t: (tw_lower[t-1], tw_upper[t-1] - tw_lower[t-1]))

    # 3. Track current state of tugboats
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tug_base[k] for k in range(num_tugboats)] # Start at base origin
    tugboat_fuel_used = [0.0] * num_tugboats
    
    # Reconstruct state from current solution
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        curr_loc = tug_base[k]
        curr_time = 0.0
        for task_id in route:
            # Transit to task entrance
            transit_key = f"{curr_loc}_{task_id}"
            transit_time = time_matrix.get(transit_key, 1000.0)
            
            # Start time is max of arrival and window
            start_time = max(curr_time + transit_time, tw_lower[task_id-1])
            
            # Fuel: transit + service
            fuel_transit = transit_time * beta[k] * tug_hp[k]
            fuel_service = service_times[task_id-1] * alpha[k] * tug_hp[k]
            
            tugboat_fuel_used[k] += (fuel_transit + fuel_service)
            curr_time = start_time + service_times[task_id-1]
            curr_loc = task_id # Simplified: task exit is same ID for matrix lookup
        
        tugboat_times[k] = curr_time
        tugboat_locs[k] = curr_loc

    # 4. Try to find the best task to add
    for task_id in uncompleted_tasks:
        max_needed = task_max_tugs[task_id-1]
        min_hp_needed = task_min_hp[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate arrival time
            transit_key = f"{tugboat_locs[k]}_{task_id}"
            transit_time = time_matrix.get(transit_key, 1000.0)
            arrival_time = tugboat_times[k] + transit_time
            
            # Feasibility check: can reach before window ends?
            if arrival_time <= tw_upper[task_id-1]:
                # Fuel check (approximate return to base)
                fuel_transit = transit_time * beta[k] * tug_hp[k]
                fuel_service = service_times[task_id-1] * alpha[k] * tug_hp[k]
                
                # Estimated return fuel
                ret_node = num_tasks + abs(tug_base[k])
                ret_key = f"{task_id}_{ret_node}"
                ret_fuel = time_matrix.get(ret_key, 0.0) * beta[k] * tug_hp[k]
                
                if tugboat_fuel_used[k] + fuel_transit + fuel_service + ret_fuel <= fuel_cap[k]:
                    # Scoring: earlier arrival and lower horsepower waste
                    score = arrival_time * 0.7 + (tug_hp[k] / (min_hp_needed + 1)) * 0.3
                    candidates.append((score, k, arrival_time))
        
        candidates.sort()
        
        # Try to satisfy requirements
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for _, k, arr in candidates:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_arrival = max(latest_arrival, arr)
            
            if len(selected_tugs) <= max_needed and current_hp >= min_hp_needed:
                # Found a valid collaborative set
                start_time = max(latest_arrival, tw_lower[task_id-1])
                
                # Final check: start time must be valid
                if start_time <= tw_upper[task_id-1]:
                    # Success! Return the operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=start_time
                    ), algorithm_data
            
            if len(selected_tugs) >= max_needed:
                break
                
    # If no task can be appended, return None
    return None, algorithm_data
import random
import math
from typing import List, Dict, Union, Tuple

def high_density_collaborative_greedy_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (Low Differentiation / High Task Overlap).
    
    Strategy: 
    1. Focus on 'Collaborative Horsepower Packing': Instance 35 characteristics suggest 
       that the bottleneck is likely the synchronization of multiple tugs for high-power tasks.
    2. Uses a 'Global Best-Fit' greedy approach with a look-ahead for base capacity.
    3. Prioritizes tasks with the earliest 'Latest Start Time' (tightest deadlines).
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # Identify completed tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Sort uncompleted tasks by urgency (Latest Start Time) and then by HP requirement (descending)
    # This helps in packing difficult tasks early.
    uncompleted_tasks.sort(key=lambda x: (task_tw_upper[x-1], -task_min_hp[x-1]))

    # 3. Track tugboat availability
    # For each tugboat: (current_location_node, available_time, total_fuel_used)
    tug_status = []
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base_map[k]
        if not route:
            tug_status.append({'loc': home_base, 'time': 0.0, 'fuel': 0.0})
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + task_duration[last_task-1]
            tug_status.append({'loc': last_task, 'time': finish_time, 'fuel': 0.0}) # Fuel tracking simplified here

    # 4. Try to schedule the most urgent task
    for task_id in uncompleted_tasks:
        min_hp_req = task_min_hp[task_id-1]
        max_tugs_allowed = task_max_tugs[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate earliest arrival at task_id from tug's current location
            travel_key = f"{tug_status[k]['loc']}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1000.0)
            arrival_time = tug_status[k]['time'] + travel_time
            
            # Must arrive before the end of the time window
            if arrival_time <= task_tw_upper[task_id-1]:
                # Heuristic score: minimize arrival time
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival
        candidates.sort(key=lambda x: x['arrival'])
        
        # Try to form a team of tugboats that meet the HP requirement
        selected_tugs = []
        current_hp = 0.0
        earliest_start = task_tw_lower[task_id-1]
        
        # We need to find a subset of candidates that can start together
        # For simplicity, we'll pick the best N candidates
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_start = max(earliest_start, cand['arrival'])
            
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Check if requirements met
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed and earliest_start <= task_tw_upper[task_id-1]:
            # Check fuel and base return for each tug (Simplified check)
            # In a real scenario, we'd check if they can reach the base after this task
            can_return = True
            for k_id in selected_tugs:
                home_base = tug_base_map[k_id]
                dest_node = num_tasks + abs(home_base)
                return_key = f"{task_id}_{dest_node}"
                if return_key not in time_matrix:
                    can_return = False
                    break
            
            if can_return:
                # Success! Return the AppendTaskOperator for the collaborative team
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=earliest_start
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
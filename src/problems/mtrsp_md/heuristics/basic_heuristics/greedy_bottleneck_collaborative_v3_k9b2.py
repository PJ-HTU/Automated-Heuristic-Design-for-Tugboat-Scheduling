import math
import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaborative_v3_k9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for MTRSP-MB designed for instances with low differentiation.
    Focuses on 'Bottleneck Task First' strategy with dynamic tugboat grouping.
    
    Strategy:
    1. Identifies tasks with the tightest time windows and highest horsepower requirements.
    2. Groups tugboats by base to minimize travel time from home bases.
    3. Handles collaborative tasks by selecting the most fuel-efficient combination 
       of tugboats that satisfy the horsepower requirement.
    4. Prioritizes tasks that are geographically clustered to save transit fuel.
    """
    
    # 1. Extract problem parameters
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
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify uncompleted tasks and rank them by "Urgency/Difficulty"
    uncompleted = []
    for i in range(1, num_tasks + 1):
        if i not in completed_tasks:
            # Urgency = 1 / (TW width + 1) * HP requirement
            tw_width = tw_upper[i-1] - tw_lower[i-1]
            urgency = (task_min_hp[i-1] / (tw_width + 0.1))
            uncompleted.append((i, urgency))
    
    # Sort by urgency descending
    uncompleted.sort(key=lambda x: x[1], reverse=True)
    
    if not uncompleted:
        return None, algorithm_data

    # 3. Track tugboat status (current time and current location)
    # Location: task index (1..n) or base index (-1..-p)
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats # Initialize with base
    
    for k in range(num_tugboats):
        base_id = tug_base[k]
        tug_locs[k] = base_id
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            tug_locs[k] = last_task
            # Estimate time: start_time + service + travel (though start_time is task-specific)
            tug_times[k] = current_sol.task_start_times[last_task] + service_times[last_task-1]

    # 4. Try to find an assignment for the most urgent task
    for task_id, _ in uncompleted:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Calculate arrival windows for each tugboat
        candidates = []
        for k in range(num_tugboats):
            curr_loc = tug_locs[k]
            # Key for time matrix: 'i_j'
            travel_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            earliest_arrival = tug_times[k] + travel_time
            arrival_at_task = max(earliest_arrival, tw_lower[task_id-1])
            
            if arrival_at_task <= tw_upper[task_id-1]:
                # Score candidate: travel time + fuel efficiency factor
                # We prefer tugboats that can arrive earlier
                candidates.append({
                    'id': k,
                    'arrival': arrival_at_task,
                    'hp': tug_hp[k],
                    'base': tug_base[k]
                })
        
        # Sort candidates by arrival time
        candidates.sort(key=lambda x: x['arrival'])
        
        # Try to satisfy HP requirement with up to max_vessels
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid group!
                    # Check if returning to base later is possible (simplified check)
                    # Create the operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_arrival
                    ), algorithm_data
                else:
                    # Too many vessels, try to swap smaller HP tugs for larger ones
                    # (Simplified: just break and try next task)
                    break
        
    # If no task can be appended, return None
    return None, algorithm_data
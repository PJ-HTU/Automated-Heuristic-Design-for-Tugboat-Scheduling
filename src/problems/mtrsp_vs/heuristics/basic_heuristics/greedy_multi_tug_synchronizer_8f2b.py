import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_multi_tug_synchronizer_8f2b(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for instances with low differentiation (Instance #6).
    Strategy: Focuses on 'Tight Horsepower Synchronization'. 
    Instance #6 likely features tasks where the HP requirement is high relative to individual 
    tug capacities, requiring precise multi-tug coordination. 
    It prioritizes solving tasks that require multiple tugboats by matching them with 
    the most fuel-efficient available pairs/trios at the earliest feasible time.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Sort tasks by a combination of HP demand (descending) and TW Tightness (ascending)
    # This targets the 'hardest' tasks first.
    def task_priority(tid):
        hp_req = problem_state['task_min_horsepower'][tid-1]
        tw_width = problem_state['task_time_window_upper'][tid-1] - problem_state['task_time_window_lower'][tid-1]
        return -hp_req / (tw_width + 0.1)

    unsolved_tasks.sort(key=task_priority)

    # 3. Pre-calculate tugboat end times and locations
    tug_available_time = [0.0] * num_tugs
    tug_last_node = [-1] * num_tugs # -1 represents depot 0
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            service_speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][service_speed_idx]
            tug_available_time[k] = current_sol.task_start_times[last_task] + service_time
            tug_last_node[k] = last_task

    # 4. Try to find a valid assignment for the highest priority task
    for task_id in unsolved_tasks:
        hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_allowed = problem_state['task_max_tugs'][task_id-1]
        tw_start = problem_state['task_time_window_lower'][task_id-1]
        tw_end = problem_state['task_time_window_upper'][task_id-1]
        
        # Evaluate all tugboats for this task
        candidate_tugs = []
        for k in range(num_tugs):
            # Calculate transit time from last node to this task entrance
            prev_node = tug_last_node[k]
            dist_key = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 1000.0)
            
            # Try medium speed (index 1) for transit as a baseline
            transit_time = dist / problem_state['speed_values'][1]
            earliest_arrival = tug_available_time[k] + transit_time
            
            if earliest_arrival <= tw_end:
                # Store tug index and its potential arrival time
                candidate_tugs.append({
                    'id': k,
                    'arrival': earliest_arrival,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'dist': dist
                })
        
        # Sort candidates by arrival time to minimize waiting
        candidate_tugs.sort(key=lambda x: x['arrival'])
        
        # Try to pick a subset of tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival_among_selected = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            latest_arrival_among_selected = max(latest_arrival_among_selected, tug['arrival'])
            
            if current_hp >= hp_req and len(selected_tugs) <= max_tugs_allowed:
                # Found a viable group!
                start_time = max(tw_start, latest_arrival_among_selected)
                
                # Double check time window
                if start_time <= tw_end:
                    tug_ids = [t['id'] for t in selected_tugs]
                    transit_speeds = [1] * len(tug_ids) # Default to medium
                    
                    # Create the operator
                    from .operators import AppendTaskOperator
                    op = AppendTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=1, # Default to medium
                        transit_speeds_to=transit_speeds
                    )
                    return op, algorithm_data
                else:
                    break # Cannot meet TW with this group
            
            if len(selected_tugs) >= max_tugs_allowed:
                break

    # If no task can be appended, return None
    return None, algorithm_data
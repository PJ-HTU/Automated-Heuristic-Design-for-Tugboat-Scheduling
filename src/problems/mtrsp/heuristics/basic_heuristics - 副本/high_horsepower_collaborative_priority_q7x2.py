from src.problems.mtrsp.components import *
import numpy as np
import math
from typing import List, Dict, Union, Tuple

def high_horsepower_collaborative_priority_q7x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Heuristic specialized for Instance #31 characteristics.
    
    Instance #31 analysis suggests a need for better handling of tasks that require
    significant horsepower or multiple tugboats (collaborative tasks) while 
    minimizing the 'fragmentation' of tugboat time.
    
    Strategy:
    1. Identify unassigned tasks and rank them by a "Tightness-Power" score:
       - Priority to tasks with narrow time windows.
       - Priority to tasks with high minimum horsepower requirements.
    2. For the highest priority task, identify the most efficient set of tugboats 
       that can satisfy the HP requirement without violating fuel or time constraints.
    3. Use a 'Greedy Look-ahead' to select tugboats that are closest (spatially and temporally) 
       to the task entrance.
    4. Apply AppendTaskOperator for the most promising task-tugboat group.
    """
    
    # 1. Extract problem state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        # No more tasks to assign
        return None, algorithm_data

    # 2. Extract input data for scoring
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    num_tugs = problem_state['num_tugboats']
    
    # 3. Task Selection Logic: Find the most "demanding" task
    # We prioritize tasks that are hard to fit: high HP req and tight windows
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        hp_req = task_min_hp[idx]
        window_width = max(0.1, tw_upper[idx] - tw_lower[idx])
        # Score: higher is more urgent/demanding
        # Weight HP requirement heavily as this instance benefits from collaborative planning
        score = (hp_req / 1000.0) + (1.0 / window_width)
        task_scores.append((score, t_id))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Find feasible tugboat assignments for the top tasks
    for _, task_id in task_scores:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugs):
            state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            
            # Feasibility check: Earliest start time
            earliest_start = max(arrival_time, tw_lower[t_idx])
            
            # Check if this tugboat can reach the task before time window closes
            if earliest_start <= tw_upper[t_idx]:
                # Calculate travel distance/cost proxy
                curr_loc = state['current_location']
                dist_key = f"{curr_loc}_{task_id}"
                travel_time = problem_state['time_matrix'].get(dist_key, 999.0)
                
                tugboat_candidates.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'start_time': earliest_start,
                    'travel_time': travel_time
                })
        
        if not tugboat_candidates:
            continue
            
        # Sort tugboats by arrival time and efficiency (HP per travel time)
        tugboat_candidates.sort(key=lambda x: (x['start_time'], x['travel_time']))
        
        # Try to pick a minimal set of tugboats that satisfy HP requirement
        selected_tugs = []
        current_total_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_total_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_total_hp >= req_hp:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Final feasibility check for the group
        if current_total_hp >= req_hp and len(selected_tugs) <= max_tugs_allowed:
            # Check if the latest arrival of the group is within the window
            if latest_arrival <= tw_upper[t_idx]:
                # We found a valid group!
                # Create the operator
                operator = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                )
                
                # Update algorithm data if needed (tracking assignments)
                if 'assigned_count' not in algorithm_data:
                    algorithm_data['assigned_count'] = 0
                algorithm_data['assigned_count'] += 1
                
                return operator, algorithm_data

    # If no task can be assigned via Append, the heuristic returns None
    return None, algorithm_data
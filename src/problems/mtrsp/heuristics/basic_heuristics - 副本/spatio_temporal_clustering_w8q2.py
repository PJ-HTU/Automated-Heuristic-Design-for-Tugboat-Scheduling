from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatio_temporal_clustering_w8q2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Spatio-temporal clustering heuristic.
    
    Strategy:
    1. Identify 'unassigned' tasks.
    2. Calculate a spatio-temporal distance between tasks and tugboats.
    3. Use a clustering logic to find the task that best fits an existing route's 
       geographic end-point and current time, weighted by temporal urgency.
    4. Prioritize tasks that are 'isolated' in time but 'clustered' in space.
    """
    
    # 1. Extract environment and state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    best_candidate = None
    min_clustering_score = float('inf')

    # 2. Heuristic Parameters
    # Gravity of spatial proximity vs temporal urgency
    alpha = 0.6  # Spatial weight
    beta = 0.4   # Temporal weight

    for task_id in unassigned_tasks:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Find feasible tugboat sets for this task
        # To avoid being "Greedy Collaborative", we look for the most geographically 
        # local set of tugboats that can fulfill the requirement
        
        feasible_tugboats = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            arrival_time = compute_arrival(k_id, task_id)
            
            # Basic feasibility check (time window)
            if arrival_time <= task_tw_upper[idx]:
                # Calculate Spatio-Temporal distance
                # Distance: normalized travel time
                # Time: normalized wait time
                wait_time = max(0, task_tw_lower[idx] - arrival_time)
                
                # Retrieve travel time from state location to task entrance
                curr_loc = state['current_location']
                travel_key = f"{curr_loc}_{task_id}"
                travel_time = time_matrix.get(travel_key, 10.0) 
                
                # Score calculation
                score = (alpha * travel_time) + (beta * wait_time)
                feasible_tugboats.append((k_id, score, arrival_time))
        
        if not feasible_tugboats:
            continue
            
        # Sort tugboats by clustering score (closest in time and space)
        feasible_tugboats.sort(key=lambda x: x[1])
        
        # Select minimum number of tugboats required for horsepower
        selected_tugs = []
        current_hp = 0.0
        max_score_in_group = 0.0
        latest_arrival = 0.0
        
        for k_id, score, arr in feasible_tugboats:
            selected_tugs.append(k_id)
            current_hp += tug_hp[k_id]
            max_score_in_group = max(max_score_in_group, score)
            latest_arrival = max(latest_arrival, arr)
            
            if current_hp >= required_hp or len(selected_tugs) >= max_tugs_allowed:
                break
        
        # If requirements met, evaluate this task as a candidate
        if current_hp >= required_hp and len(selected_tugs) <= max_tugs_allowed:
            # We use the max_score_in_group to represent the 'cost' of clustering these tugs
            if max_score_in_group < min_clustering_score:
                min_clustering_score = max_score_in_group
                start_time = max(latest_arrival, task_tw_lower[idx])
                best_candidate = (selected_tugs, task_id, start_time)

    # 3. Return the operator
    if best_candidate:
        tugs, tid, stime = best_candidate
        # AppendTask is used here as we are building clusters chronologically 
        # from the tugboats' current endpoints
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
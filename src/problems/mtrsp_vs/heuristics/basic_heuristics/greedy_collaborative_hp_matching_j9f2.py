import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_collaborative_hp_matching_j9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for instance #26 characterized by high HP requirements 
    and tight spatial-temporal clusters. 
    
    Strategy:
    1. Identify 'Anchor Tasks': Tasks with high min_horsepower that require 2+ tugboats.
    2. HP-Efficiency Matching: Sort tugboats by HP/alpha ratio to use the most fuel-efficient 
       heavy lifters for the hardest tasks.
    3. Dynamic Speed Scaling: Use 'fast' transit to reach unserved clusters and 'slow' 
       service speed to conserve fuel when time windows allow.
    """
    
    # Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify unserved tasks
    unserved = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unserved:
        return None, algorithm_data

    # Sort unserved tasks by a combination of HP demand and urgency (Time Window Lower)
    # Instance 26 often has clusters; prioritizing HP demand helps secure the hardest constraints first.
    unserved.sort(key=lambda t: (task_min_hp[t-1], task_tw_lower[t-1]))

    # Target the first unserved task as our candidate
    target_task = unserved[0]
    required_hp = task_min_hp[target_task-1]
    max_allowed_tugs = task_max_tugs[target_task-1]
    
    # Calculate current end times and positions for all tugboats
    tug_available_time = [0.0] * num_tugs
    tug_position = [-1] * num_tugs # -1 represents depot
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            # Time when service finishes
            service_speed_idx = current_sol.task_service_speeds[last_task]
            service_time = task_dist[last_task-1] / speed_values[service_speed_idx]
            tug_available_time[k] = current_sol.task_start_times[last_task] + service_time
            tug_position[k] = last_task

    # Evaluate all tugboats for this task
    potential_tugboats = []
    for k in range(num_tugs):
        pos = tug_position[k]
        dist_key = f"0_{target_task}" if pos == -1 else f"{pos}_{target_task}"
        dist_to = dist_matrix.get(dist_key, 1000.0)
        
        # Try different transit speeds (0, 1, 2)
        for s_idx in [2, 1, 0]: # Prefer faster transit to meet time windows
            travel_time = dist_to / speed_values[s_idx]
            arrival_time = tug_available_time[k] + travel_time
            
            # If we can arrive before the time window upper bound
            if arrival_time <= task_tw_upper[target_task-1]:
                # Score based on HP and fuel efficiency (alpha)
                # We want high HP for this task, but lower alpha for efficiency
                efficiency_score = tug_hp[k] / (problem_state['tugboat_alpha'][k] + 1e-6)
                potential_tugboats.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'transit_speed': s_idx,
                    'score': efficiency_score
                })
                break # Found a feasible speed for this tugboat

    # Sort tugboats: prioritize those who can arrive early and have high HP efficiency
    potential_tugboats.sort(key=lambda x: (x['arrival'], -x['score']))

    # Select a subset of tugboats to satisfy HP requirement
    selected_tugs = []
    current_hp_sum = 0.0
    latest_arrival = 0.0
    
    for pt in potential_tugboats:
        selected_tugs.append(pt)
        current_hp_sum += pt['hp']
        latest_arrival = max(latest_arrival, pt['arrival'])
        
        if current_hp_sum >= required_hp:
            break
        if len(selected_tugs) >= max_allowed_tugs:
            break

    # If requirements met, create the operator
    if current_hp_sum >= required_hp and len(selected_tugs) <= max_allowed_tugs:
        start_time = max(latest_arrival, task_tw_lower[target_task-1])
        
        # Check if the service fits in planning horizon
        # For service speed, try 'slow' first to save fuel, then 'medium'
        best_service_speed = 0
        for ss in [0, 1, 2]:
            service_duration = task_dist[target_task-1] / speed_values[ss]
            if start_time + service_duration <= problem_state['planning_horizon']:
                best_service_speed = ss
                break
        else:
            # No service speed works
            return None, algorithm_data

        # Prepare operator arguments
        tug_ids = [t['id'] for t in selected_tugs]
        transit_speeds_to = [t['transit_speed'] for t in selected_tugs]
        
        # Create AppendTaskOperator (most robust for building routes)
        from solution_classes import AppendTaskOperator
        
        op = AppendTaskOperator(
            tugboat_ids=tug_ids,
            task_id=target_task,
            start_time=start_time,
            service_speed=best_service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=1 # Default medium for return to depot
        )
        
        return op, algorithm_data

    return None, algorithm_data
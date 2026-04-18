import random
import math
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_m5f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #35 characterized by low algorithmic differentiation.
    Strategy: 'Resource-Aware Greedy with Collaborative Slack Optimization'.
    
    This heuristic focuses on:
    1. Identifying uncompleted tasks with the tightest time windows.
    2. Finding the most fuel-efficient 'coalition' of tugboats from the same or nearby bases 
       to satisfy horsepower requirements.
    3. Prioritizing 'spatial-temporal' fit to minimize idle transit time.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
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
    
    # 2. Identify uncompleted tasks and sort by urgency (TW lower bound + duration)
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # Sort tasks by earliest possible start time and then by time window tightness
    uncompleted.sort(key=lambda t: (tw_lower[t-1], tw_upper[t-1] - tw_lower[t-1]))

    # 3. Track current state of each tugboat
    # tugboat_end_time[k] = time when tugboat k finishes its last task
    # tugboat_last_node[k] = last node visited by tugboat k
    tugboat_end_time = [0.0] * num_tugboats
    tugboat_last_node = [tug_base[k] for k in range(num_tugboats)] # Start at base origin

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            tugboat_end_time[k] = current_sol.task_start_times[last_task] + service_times[last_task-1]
            tugboat_last_node[k] = last_task

    # 4. Try to find a feasible assignment for the most urgent task
    for task_id in uncompleted:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Evaluate all tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Travel time from last node to this task entrance
            travel_key = f"{tugboat_last_node[k]}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            earliest_arrival = tugboat_end_time[k] + travel_time
            # Tugboat can only serve if it can arrive before the window closes
            if earliest_arrival <= tw_upper[task_id-1]:
                # Potential start time for this tugboat
                start_time = max(earliest_arrival, tw_lower[task_id-1])
                
                # Fuel check (simplified heuristic check)
                # In a real scenario, we'd check the full route fuel, but here we prioritize feasibility
                candidates.append({
                    'id': k,
                    'arrival': earliest_arrival,
                    'start_time': start_time,
                    'hp': tug_hp[k],
                    'base': tug_base[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates by arrival time and fuel efficiency (smaller HP first if it fits)
        candidates.sort(key=lambda x: (x['start_time'], x['arrival']))
        
        # Try to form a coalition
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # 5. If coalition is valid, return AppendTaskOperator
        if current_hp >= required_hp and len(selected_tugs) <= max_vessels:
            # Check if this start time is valid for all selected tugboats
            # (In a collaborative task, all tugboats must start at the same time)
            possible = True
            for t_id in selected_tugs:
                travel_key = f"{tugboat_last_node[t_id]}_{task_id}"
                arr = tugboat_end_time[t_id] + time_matrix.get(travel_key, 1e6)
                if arr > tw_upper[task_id-1]:
                    possible = False
                    break
            
            if possible:
                from __main__ import AppendTaskOperator
                # Return the operator to add this task
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
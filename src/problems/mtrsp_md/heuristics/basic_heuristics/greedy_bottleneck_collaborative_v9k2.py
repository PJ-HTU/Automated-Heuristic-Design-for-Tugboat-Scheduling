import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaborative_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for instances with low differentiation, focusing on 
    efficiently filling tugboat capacity by prioritizing tasks that require 
    collaborative effort and are geographically clustered near specific bases.
    
    Strategy:
    1. Identify uncompleted tasks.
    2. Sort tasks by a 'bottleneck score': (Required Horsepower / Time Window Tightness).
    3. For each task, identify a 'primary' base that is closest to the task.
    4. Attempt to assign the task to a group of tugboats from that base (or nearby)
       that can satisfy the horsepower requirement with minimum fuel/time waste.
    """
    
    # 1. Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    current_sol = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate bottleneck scores for uncompleted tasks
    # Score = (Required HP) / (Length of Time Window + 1)
    task_scores = []
    for t_idx in uncompleted_tasks:
        idx = t_idx - 1 # 0-indexed for lists
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        score = task_min_hp[idx] / (tw_width + 0.5)
        task_scores.append((t_idx, score))
    
    # Sort tasks by bottleneck score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 4. Try to find a feasible assignment for the most 'bottlenecked' task
    for task_id, _ in task_scores:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find candidate tugboats and their current status
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            home_base = tug_base_map[k]
            
            # Determine current location and time
            if not route:
                curr_loc = str(home_base)
                curr_time = 0.0
            else:
                last_task = route[-1]
                curr_loc = str(last_task)
                # Estimate time: start_time + service_time
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
            
            # Calculate travel time to this task
            travel_key = f"{curr_loc}_{task_id}"
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                arrival_time = curr_time + travel_time
                
                # Check if tug can reach before time window upper bound
                if arrival_time <= task_tw_upper[t_idx]:
                    # Priority: 1. Earlier arrival, 2. Higher HP efficiency
                    efficiency = tugboat_hp[k]
                    candidates.append({
                        'id': k,
                        'arrival': max(arrival_time, task_tw_lower[t_idx]),
                        'hp': tugboat_hp[k]
                    })
        
        # Sort candidates by arrival time
        candidates.sort(key=lambda x: x['arrival'])
        
        # Try to form a group of tugboats
        selected_tugs = []
        current_hp = 0.0
        earliest_start = task_tw_lower[t_idx]
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_start = max(earliest_start, cand['arrival'])
            
            if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
                # Found a valid group!
                # Double check planning horizon
                if earliest_start + task_service_time[t_idx] <= problem_state['planning_horizon']:
                    # Create the operator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=earliest_start
                    )
                    return op, algorithm_data
            
            if len(selected_tugs) >= max_tugs:
                break

    # If no task can be appended, return None
    return None, algorithm_data
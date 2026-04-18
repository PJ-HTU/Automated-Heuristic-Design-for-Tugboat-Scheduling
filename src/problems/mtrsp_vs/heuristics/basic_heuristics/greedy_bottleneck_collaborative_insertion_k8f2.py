import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_bottleneck_collaborative_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #14 characterized by low performance differentiation.
    Strategy: "Bottleneck-First Collaborative Insertion"
    
    This heuristic focuses on:
    1. Identifying tasks with high horsepower requirements relative to available tugboats.
    2. Prioritizing tasks with tight time windows and high service distances.
    3. Dynamically choosing transit speeds to maximize the probability of fitting tasks into existing routes.
    4. Explicitly handling multi-tugboat requirements by selecting the most HP-efficient combinations.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Task Prioritization: Score based on HP demand, distance, and TW tightness
    task_scores = []
    for t_idx in unsolved_tasks:
        s = t_idx - 1
        hp_req = problem_state['task_min_horsepower'][s]
        tw_width = problem_state['task_time_window_upper'][s] - problem_state['task_time_window_lower'][s]
        dist = problem_state['task_service_distance'][s]
        # Higher score = higher priority
        score = (hp_req / 1000.0) + (dist / 5.0) - (tw_width / 10.0)
        task_scores.append((t_idx, score))
    
    # Sort tasks by priority score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Get tugboat info
    tug_hp = problem_state['tugboat_horsepower']
    
    for task_id, _ in task_scores:
        s_idx = task_id - 1
        hp_needed = problem_state['task_min_horsepower'][s_idx]
        max_tugs_allowed = problem_state['task_max_tugs'][s_idx]
        tw_start = problem_state['task_time_window_lower'][s_idx]
        tw_end = problem_state['task_time_window_upper'][s_idx]
        
        # 2. Find feasible tugboat combinations
        # For Instance 14, we prioritize tugboats with higher HP to minimize number of tugboats used
        available_tugs = sorted(range(num_tugs), key=lambda k: tug_hp[k], reverse=True)
        
        # Try to find a subset of tugboats that can fulfill the HP requirement
        selected_tugs = []
        current_hp = 0.0
        for tug_id in available_tugs:
            selected_tugs.append(tug_id)
            current_hp += tug_hp[tug_id]
            if current_hp >= hp_needed and len(selected_tugs) <= max_tugs_allowed:
                break
        
        if current_hp < hp_needed or len(selected_tugs) > max_tugs_allowed:
            continue # Try next task

        # 3. Determine timing and speeds
        # We try to start as early as possible within the window
        # Calculate transit times for each selected tugboat to reach the task
        latest_arrival = -1.0
        transit_speeds_to = []
        
        feasible_combination = True
        for tug_id in selected_tugs:
            route = current_sol.routes[tug_id]
            last_node = route[-1] if route else -1
            dist_key = f"{last_node if last_node != -1 else 0}_{task_id}"
            dist_to = problem_state['distance_matrix'].get(dist_key, 100.0)
            
            # Calculate earliest arrival at fast speed (index 2)
            ready_time = 0.0
            if route:
                prev_task = route[-1]
                p_idx = prev_task - 1
                prev_start = current_sol.task_start_times[prev_task]
                prev_speed = current_sol.task_service_speeds[prev_task]
                prev_service_time = problem_state['task_service_distance'][p_idx] / problem_state['speed_values'][prev_speed]
                ready_time = prev_start + prev_service_time
            
            # Try to reach the task using fast speed to minimize wait
            travel_time = dist_to / problem_state['speed_values'][2]
            arrival_time = ready_time + travel_time
            
            if arrival_time > tw_end:
                feasible_combination = False
                break
            
            latest_arrival = max(latest_arrival, arrival_time)
            transit_speeds_to.append(2) # Default to fast to ensure feasibility

        if not feasible_combination:
            continue

        # Start time is the max of earliest possible arrival and TW lower bound
        actual_start_time = max(latest_arrival, tw_start)
        
        # 4. Create Operator
        # Default service speed to medium (1) to balance fuel and time
        # Default transit speed from to depot to medium (1)
        from .operators import AppendTaskOperator
        
        # Check if this task is already partially assigned (shouldn't happen with our logic but for safety)
        if task_id in current_sol.task_tugboats:
            continue

        return AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=task_id,
            start_time=actual_start_time,
            service_speed=1,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=[1] * len(selected_tugs)
        ), algorithm_data

    return None, algorithm_data
import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_insertion_v2x8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on maximizing task execution by identifying the most constrained tasks 
    (high HP demand / narrow windows) and building collaborative tugboat groups 
    using a 'look-ahead' slack evaluation that prioritizes fuel-efficient service 
    speeds while using faster transit speeds to maintain schedule.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    current_sol = problem_state['current_solution']
    
    # Identify solved and unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        # If all tasks are solved, try a local adjustment or return None
        return None, algorithm_data

    # 2. Scoring Unsolved Tasks
    # Strategy: Prioritize tasks with high HP demand and narrow time windows
    task_scores = []
    for t_id in unsolved_tasks:
        idx = t_id - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        # Weighting: High HP and Low TW width are "harder"
        score = hp_req / (tw_width + 0.5) 
        task_scores.append((score, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    target_task_id = task_scores[0][1]
    target_idx = target_task_id - 1
    
    # 3. Find Best Tugboat Combination
    # Calculate current end times and positions for all tugboats
    tug_info = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if not route:
            curr_pos = -1 # Depot
            curr_time = 0.0
        else:
            last_task = route[-1]
            curr_pos = last_task
            # Get arrival time at last task and add service time
            start_t = current_sol.task_start_times[last_task]
            speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][speed_idx]
            curr_time = start_t + service_time
        tug_info.append({'id': k, 'time': curr_time, 'pos': curr_pos})

    # Filter tugboats that can reach the task within time window
    potential_tugs = []
    for info in tug_info:
        k = info['id']
        dist_key = f"{info['pos']}_{target_task_id}" if info['pos'] != -1 else f"0_{target_task_id}"
        dist = problem_state['distance_matrix'].get(dist_key, 1000.0)
        
        # Try transit at medium speed (index 1)
        transit_time = dist / problem_state['speed_values'][1]
        earliest_arrival = info['time'] + transit_time
        
        if earliest_arrival <= problem_state['task_time_window_upper'][target_idx]:
            # Calculate cost contribution (distance to task)
            potential_tugs.append({
                'id': k, 
                'arrival': earliest_arrival, 
                'hp': problem_state['tugboat_horsepower'][k],
                'dist': dist
            })

    # Sort potential tugs by earliest arrival and distance
    potential_tugs.sort(key=lambda x: (x['arrival'], x['dist']))

    # 4. Form a Coalition to satisfy Horsepower
    selected_tugs = []
    current_hp = 0.0
    required_hp = problem_state['task_min_horsepower'][target_idx]
    max_tugs_allowed = problem_state['task_max_tugs'][target_idx]
    
    latest_arrival = 0.0
    for tug in potential_tugs:
        selected_tugs.append(tug['id'])
        current_hp += tug['hp']
        latest_arrival = max(latest_arrival, tug['arrival'])
        
        if current_hp >= required_hp:
            break
        if len(selected_tugs) >= max_tugs_allowed:
            break

    # 5. Build Operator if Requirements Met
    if current_hp >= required_hp:
        # Determine start time: max of latest arrival and window lower bound
        start_time = max(latest_arrival, problem_state['task_time_window_lower'][target_idx])
        
        # Determine transit speeds (0=slow, 1=medium, 2=fast)
        # If we have plenty of time, go slow. If tight, go fast.
        transit_speeds_to = []
        for k_id in selected_tugs:
            info = next(item for item in tug_info if item['id'] == k_id)
            dist_key = f"{info['pos']}_{target_task_id}" if info['pos'] != -1 else f"0_{target_task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 0.0)
            
            # Check if slow transit is possible
            slow_arrival = info['time'] + (dist / 6.0)
            if slow_arrival <= start_time:
                transit_speeds_to.append(0)
            elif info['time'] + (dist / 10.0) <= start_time:
                transit_speeds_to.append(1)
            else:
                transit_speeds_to.append(2)

        # Service speed level (default to medium=1 for balance)
        service_speed = 1 
        
        # Create the operator
        from solution_classes import AppendTaskOperator
        op = AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=target_task_id,
            start_time=start_time,
            service_speed=service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=1 # Default medium return to depot
        )
        return op, algorithm_data

    return None, algorithm_data
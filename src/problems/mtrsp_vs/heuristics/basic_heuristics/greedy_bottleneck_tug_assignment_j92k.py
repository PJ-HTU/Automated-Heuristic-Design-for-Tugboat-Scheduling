import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_bottleneck_tug_assignment_j92k(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Instance Analysis:
    - High horsepower requirements relative to tug capacity (low HP supply/demand ratio).
    - Tight time windows (high tw_tightness).
    - Low CV in performance suggests a "bottleneck" structure where the sequence of 
      high-HP tasks determines the feasibility of the entire schedule.
    
    Strategy: 
    1. Sort tasks by a 'bottleneck score': (Min HP / Max Tugs) * (1 / Time Window Width).
    2. For each task, identify the 'Optimal Tug Set': A combination of tugs that meets 
       Min HP requirement with minimum excess HP (to save fuel and keep tugs free).
    3. Use a 'Look-ahead' time check: Prefer speeds that just barely meet the next 
       available task's time window to minimize fuel consumption.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Rank Tasks by Bottleneck Score
    # Higher score = harder to fit/more critical
    task_scores = []
    for tid in unsolved_tasks:
        idx = tid - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_width = max(0.1, problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx])
        arrival_urgency = 1.0 / (problem_state['task_time_window_lower'][idx] + 1.0)
        # Score favors high HP, tight windows, and early tasks
        score = (hp_req * arrival_urgency) / tw_width
        task_scores.append((score, tid))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    target_task_id = task_scores[0][1]
    target_idx = target_task_id - 1
    
    # 3. Find Best Tug Combination for the Target Task
    # Calculate current availability of each tug
    tug_end_times = [0.0] * num_tugs
    tug_positions = [-1] * num_tugs # -1 represents depot
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            last_idx = last_task - 1
            # End time = start time + service time
            s_speed = current_sol.task_service_speeds[last_task]
            service_time = problem_state['task_service_distance'][last_idx] / problem_state['speed_values'][s_speed]
            tug_end_times[k] = current_sol.task_start_times[last_task] + service_time
            tug_positions[k] = last_task

    # Screen tugs by feasibility (can they reach the task window?)
    feasible_tugs = []
    for k in range(num_tugs):
        pos = tug_positions[k]
        dist_key = f'0_{target_task_id}' if pos == -1 else f'{pos}_{target_task_id}'
        dist = problem_state['distance_matrix'].get(dist_key, 999.0)
        
        # Check if even at max speed it can make it
        min_transit_time = dist / problem_state['speed_values'][2]
        if tug_end_times[k] + min_transit_time <= problem_state['task_time_window_upper'][target_idx]:
            # Store (earliest_arrival, horsepower, tug_id)
            feasible_tugs.append({
                'id': k,
                'hp': problem_state['tugboat_horsepower'][k],
                'earliest_arrival': tug_end_times[k] + min_transit_time,
                'dist': dist
            })

    if not feasible_tugs:
        # No tugs can reach this bottleneck task; skip it in this iteration
        # In a real hyper-heuristic, we'd return a 'Null' or try next task
        if len(task_scores) > 1:
            target_task_id = task_scores[1][1]
            target_idx = target_task_id - 1
        else:
            return None, algorithm_data

    # 4. Select Subset of Tugs to satisfy HP requirement
    # Sort feasible tugs by HP descending to satisfy requirement with fewer tugs
    feasible_tugs.sort(key=lambda x: x['hp'], reverse=True)
    
    selected_tugs = []
    accumulated_hp = 0.0
    max_allowed = problem_state['task_max_tugs'][target_idx]
    hp_req = problem_state['task_min_horsepower'][target_idx]
    
    for tug_info in feasible_tugs:
        if len(selected_tugs) < max_allowed:
            selected_tugs.append(tug_info)
            accumulated_hp += tug_info['hp']
            if accumulated_hp >= hp_req:
                break
                
    if accumulated_hp < hp_req:
        return None, algorithm_data

    # 5. Determine Start Time and Speeds
    # Start time is the maximum of (earliest arrival of all selected tugs, task opening)
    arrival_times_slow = []
    for t_info in selected_tugs:
        # Try medium speed (index 1) as a baseline for transit
        arrival_times_slow.append(tug_end_times[t_info['id']] + (t_info['dist'] / problem_state['speed_values'][1]))
    
    proposed_start = max(max(arrival_times_slow), problem_state['task_time_window_lower'][target_idx])
    
    # Ensure it's within window
    if proposed_start > problem_state['task_time_window_upper'][target_idx]:
        proposed_start = problem_state['task_time_window_upper'][target_idx]

    # Service speed: Use Slow (0) if time permits to save fuel, otherwise Medium (1)
    service_dist = problem_state['task_service_distance'][target_idx]
    if proposed_start + (service_dist / problem_state['speed_values'][0]) <= problem_state['planning_horizon']:
        chosen_service_speed = 0
    else:
        chosen_service_speed = 1

    # Transit speeds to task
    transit_speeds_to = []
    for t_info in selected_tugs:
        dist = t_info['dist']
        available_time = proposed_start - tug_end_times[t_info['id']]
        if dist == 0:
            transit_speeds_to.append(1)
            continue
        
        # Pick slowest speed that meets the start time
        speed_idx = 2 # Default fast
        for s_idx in [0, 1, 2]:
            if dist / problem_state['speed_values'][s_idx] <= available_time + 1e-6:
                speed_idx = s_idx
                break
        transit_speeds_to.append(speed_idx)

    # 6. Generate Operator
    from .operators import AppendTaskOperator
    
    op = AppendTaskOperator(
        tugboat_ids=[t['id'] for t in selected_tugs],
        task_id=target_task_id,
        start_time=float(proposed_start),
        service_speed=chosen_service_speed,
        transit_speeds_to=transit_speeds_to,
        transit_speeds_from=[1] * len(selected_tugs) # Medium speed back to depot
    )
    
    return op, algorithm_data
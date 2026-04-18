import math
import random
from typing import List, Dict, Union, Optional, Tuple

def greedy_collaborative_insertion_i6_a9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #6 designed to handle low algorithmic differentiation 
    by focusing on 'Collaborative Resource Clustering'. 
    
    Strategy:
    1. Identify 'Hard-to-Satisfy' tasks based on Horsepower/Tugboat requirements.
    2. Use a 'Virtual Tugboat' concept to group tugboats that have high spatial-temporal 
       proximity to solve multi-tugboat tasks early.
    3. Optimize speed levels specifically for transit to squeeze more tasks into a single 
       planning horizon, while maintaining medium service speeds.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Rank unsolved tasks by a 'Difficulty Score'
    # High HP demand + Tight Time Window + Large Distance = High Priority
    task_scores = []
    for tid in unsolved_tasks:
        idx = tid - 1
        hp_demand = problem_state['task_min_horsepower'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        
        # Difficulty = (HP / AvgHP) + (1 / TW_Width)
        score = (hp_demand / 5000.0) + (5.0 / max(tw_width, 0.5)) + (max_tugs * 0.5)
        task_scores.append((score, tid))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    target_task = task_scores[0][1]
    t_idx = target_task - 1
    
    # 2. Find tugboats to satisfy this task
    min_hp_req = problem_state['task_min_horsepower'][t_idx]
    max_tugs_req = problem_state['task_max_tugs'][t_idx]
    
    # Calculate current end times and positions for all tugboats
    tug_stats = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if not route:
            curr_pos = '0'
            curr_time = 0.0
        else:
            last_task = route[-1]
            curr_pos = str(last_task)
            # Estimate end time
            start_t = current_sol.task_start_times[last_task]
            s_speed = current_sol.task_service_speeds[last_task]
            s_dist = problem_state['task_service_distance'][last_task-1]
            s_time = s_dist / problem_state['speed_values'][s_speed]
            curr_time = start_t + s_time
            
        tug_stats.append({
            'id': k,
            'pos': curr_pos,
            'time': curr_time,
            'hp': problem_state['tugboat_horsepower'][k]
        })
    
    # 3. Try to find a feasible combination of tugboats
    # Sort tugboats by arrival time to the target task entrance
    dist_matrix = problem_state['distance_matrix']
    arrival_options = []
    for ts in tug_stats:
        dist_key = f"{ts['pos']}_{target_task}"
        dist = dist_matrix.get(dist_key, 100.0)
        # Try fast transit (speed level 2) to be aggressive
        transit_time = dist / problem_state['speed_values'][2]
        arrival_time = max(ts['time'] + transit_time, problem_state['task_time_window_lower'][t_idx])
        
        if arrival_time <= problem_state['task_time_window_upper'][t_idx]:
            arrival_options.append((arrival_time, ts['id'], dist))
            
    arrival_options.sort(key=lambda x: x[0])
    
    selected_tugs = []
    current_hp = 0.0
    latest_arrival = 0.0
    
    for arr_time, tug_id, dist in arrival_options:
        selected_tugs.append(tug_id)
        current_hp += problem_state['tugboat_horsepower'][tug_id]
        latest_arrival = max(latest_arrival, arr_time)
        
        if current_hp >= min_hp_req:
            break
            
    if current_hp < min_hp_req or len(selected_tugs) > max_tugs_req:
        # Fallback: try to just append the easiest possible task to a single tugboat
        # (This helps move the solution when the high-difficulty task is impossible)
        for _, tid in reversed(task_scores):
            idx = tid - 1
            for k in range(num_tugs):
                if problem_state['tugboat_horsepower'][k] >= problem_state['task_min_horsepower'][idx]:
                    # Simple append logic
                    return AppendTaskOperator(
                        tugboat_ids=k,
                        task_id=tid,
                        start_time=problem_state['task_time_window_lower'][idx],
                        service_speed=1, # Medium
                        transit_speeds_to=2, # Fast
                        transit_speeds_from=1
                    ), algorithm_data
        return None, algorithm_data

    # 4. Construct the Operator
    # We use service speed 1 (medium) as a fuel-efficient but safe default
    # We use transit speed 2 (fast) to ensure we meet the synchronized start time
    
    from .operators import AppendTaskOperator
    
    try:
        op = AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=target_task,
            start_time=latest_arrival,
            service_speed=1,
            transit_speeds_to=[2] * len(selected_tugs),
            transit_speeds_from=[1] * len(selected_tugs)
        )
        return op, algorithm_data
    except Exception:
        return None, algorithm_data
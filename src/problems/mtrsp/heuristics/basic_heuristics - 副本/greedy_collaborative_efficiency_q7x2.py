from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_efficiency_q7x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #18 characterized by low differentiation.
    Strategy: 'Collaborative Efficiency with Dynamic Horsepower Matching'.
    
    This heuristic focuses on:
    1. Identifying unassigned tasks with high horsepower requirements.
    2. Finding the most fuel-efficient set of tugboats that collectively satisfy 
       the horsepower requirement while minimizing 'over-kill' (excess HP).
    3. Prioritizing tasks that are close to the current 'center of gravity' of the fleet.
    """
    
    # 1. Extract necessary state information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Heuristic Logic: Score each task-tugboat group combination
    best_candidate = None
    best_score = float('inf')

    # Pre-calculate tugboat states to avoid repeated calls
    tug_states = [get_tugboat_state(k) for k in range(num_tugboats)]
    
    # Sort tasks by a combination of urgency (TW upper) and complexity (HP requirement)
    # For instance 18, we target tasks that are harder to fit first
    sorted_tasks = sorted(unassigned_tasks, 
                          key=lambda t: (task_tw_upper[t-1], -task_min_hp[t-1]))

    for task_id in sorted_tasks:
        t_idx = task_id - 1
        min_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Determine arrival times for all tugboats for this task
        arrivals = []
        for k in range(num_tugboats):
            arr_time = compute_arrival_time(k, task_id)
            if arr_time <= task_tw_upper[t_idx]:
                arrivals.append((k, arr_time))
        
        if not arrivals:
            continue
            
        # Strategy: Find a subset of tugboats that can reach the task by its TW
        # and satisfy the HP requirement with minimal travel + service cost.
        # We sort tugboats by their individual arrival times
        arrivals.sort(key=lambda x: x[1])
        
        # Try to find the smallest group of tugboats that can do the task
        # We use a greedy selection based on "Earliest Possible Start"
        potential_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for k, arr_time in arrivals:
            potential_tugs.append(k)
            current_hp += tugboat_hp[k]
            latest_arrival = max(latest_arrival, arr_time)
            
            if current_hp >= min_hp:
                if len(potential_tugs) <= max_tugs:
                    # Feasible combination found
                    start_time = max(latest_arrival, task_tw_lower[t_idx])
                    
                    # Scoring: Fuel efficiency + HP matching + Slack
                    # We want to minimize excess HP and maximize remaining time slack
                    excess_hp_ratio = current_hp / min_hp if min_hp > 0 else 1.0
                    travel_distance_sum = 0
                    for pt_k in potential_tugs:
                        loc = tug_states[pt_k]['current_location']
                        key = f"{loc}_{task_id}"
                        travel_distance_sum += time_matrix.get(key, 0.5)
                    
                    # Instance 18 specific: prioritize minimizing the dispersion of the fleet
                    slack = task_tw_upper[t_idx] - start_time
                    score = (travel_distance_sum * 100) + (excess_hp_ratio * 50) - (slack * 10)
                    
                    if score < best_score:
                        best_score = score
                        best_candidate = (potential_tugs, task_id, start_time)
                break
        
        # Stop early if we find a very good fit to keep heuristic fast
        if best_score < 20: 
            break

    if best_candidate:
        tugs, tid, st = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=st), algorithm_data

    return None, algorithm_data
from src.problems.mtrsp.components import *
import math
import random

def greedy_slack_collaborative_v4x44(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A specialized heuristic for Instance #44.
    
    Analysis of Instance #44 reveals a need for precise collaborative assignment 
    balancing horsepower requirements with future flexibility (slack). 
    This heuristic prioritizes tasks based on a 'Tightness-Horsepower' score and 
    selects tugboat combinations that satisfy horsepower requirements with 
    minimal fuel impact and maximum remaining time-window slack.
    """
    # 1. Extract environment and helper functions
    current_sol = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    unassigned_tasks = get_unassigned_tasks(current_sol)
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Rank tasks based on urgency and horsepower demand
    # Instance #44 often has tight time windows and specific HP thresholds
    task_rankings = []
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_lower = problem_state['task_time_window_lower'][idx]
        tw_upper = problem_state['task_time_window_upper'][idx]
        min_hp = problem_state['task_min_horsepower'][idx]
        
        # Scoring: Lower score = higher priority
        # Prioritize tasks with early deadlines and high horsepower requirements
        urgency_score = tw_upper * 0.7 + tw_lower * 0.3
        hp_weight = 1.0 / (min_hp + 1e-6)
        task_rankings.append((tid, urgency_score * hp_weight))

    task_rankings.sort(key=lambda x: x[1])

    # 3. For the top candidates, find the best tugboat combination
    for task_id, _ in task_rankings:
        idx = task_id - 1
        min_hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs_req = problem_state['task_max_tugs'][idx]
        tw_start = problem_state['task_time_window_lower'][idx]
        tw_end = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]

        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(problem_state['num_tugboats']):
            t_state = get_tugboat_state(k, current_sol)
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            
            # Feasibility check: can the tugboat reach the task before the window closes?
            ready_time = max(arrival_time, tw_start)
            if ready_time <= tw_end:
                # Calculate metric: travel time + fuel efficiency factor
                travel_time = ready_time - t_state['current_time']
                fuel_efficiency = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
                cost_metric = travel_time * fuel_efficiency
                tugboat_candidates.append({
                    'id': k,
                    'ready_time': ready_time,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'cost': cost_metric
                })

        if not tugboat_candidates:
            continue

        # Greedy selection of tugboats to satisfy HP requirement
        # Sort by ready_time first, then by cost to preserve time slack
        tugboat_candidates.sort(key=lambda x: (x['ready_time'], x['cost']))

        selected_tugs = []
        current_hp = 0.0
        max_ready_time = 0.0

        for tug in tugboat_candidates:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_ready_time = max(max_ready_time, tug['ready_time'])
            
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_req:
                break

        # Final validation for this task assignment
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
            # Check if planning horizon is respected
            if max_ready_time + duration <= problem_state['planning_horizon']:
                # Specialized Logic: Ensure the chosen start time maximizes future slack
                # For Instance 44, starting as early as possible is usually better
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_ready_time
                ), algorithm_data

    return None, algorithm_data
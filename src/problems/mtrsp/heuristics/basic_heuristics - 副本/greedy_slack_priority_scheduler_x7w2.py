from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_slack_priority_scheduler_x7w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 analysis: Low differentiation suggests that standard greedy or bottleneck 
    approaches fail to capture the synergy between task tight time windows and horsepower 
    distribution. This heuristic uses a 'Slack-Adjusted Horsepower Synergy' ranking.
    
    It prioritizes tasks that have:
    1. Tight time windows (low slack).
    2. High horsepower requirements relative to available tugboats.
    It then selects the tugboat combination that minimizes the 'Arrival-to-Start' gap
    to preserve future flexibility.
    """
    
    # 1. Extract state and helper functions
    current_sol = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks(current_sol)
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Score unassigned tasks based on urgency and resource pressure
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        hp_req = problem_state['task_min_horsepower'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Slack is the flexibility in start time
        slack = b_s - a_s
        # Urgency: tasks ending sooner or with tighter windows
        urgency = 1.0 / (slack + 0.1) + 1.0 / (b_s + 1.0)
        # Resource Pressure: Horsepower requirement
        pressure = hp_req / (problem_state['total_available_horsepower'] / problem_state['num_tugboats'])
        
        # Combined score: high score = high priority
        score = urgency * 0.7 + pressure * 0.3
        task_scores.append((tid, score))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Try to schedule the best task with the best tugboat(s)
    # We iterate through ranked tasks to find the first one that can be feasibly scheduled
    for task_id, _ in task_scores:
        t_idx = task_id - 1
        a_s = problem_state['task_time_window_lower'][t_idx]
        b_s = problem_state['task_time_window_upper'][t_idx]
        hp_min = problem_state['task_min_horsepower'][t_idx]
        max_tugs = problem_state['task_max_tugs'][t_idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(problem_state['num_tugboats']):
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            # Earliest possible start for this tugboat
            earliest_start = max(arrival_time, a_s)
            
            if earliest_start <= b_s:
                # Check fuel (rough estimate)
                fuel_used = get_tugboat_fuel_used(k, current_sol)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    tugboat_candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'earliest_start': earliest_start,
                        'hp': problem_state['tugboat_horsepower'][k]
                    })
        
        # Sort tugboats by their earliest possible start time at this task
        tugboat_candidates.sort(key=lambda x: x['earliest_start'])
        
        # Find minimum set of tugboats to satisfy horsepower
        selected_tugs = []
        current_hp = 0.0
        latest_arrival_among_selected = 0.0
        
        for tug in tugboat_candidates:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival_among_selected = max(latest_arrival_among_selected, tug['arrival'])
            
            if current_hp >= hp_min:
                break
        
        # Check feasibility of the group
        if current_hp >= hp_min and len(selected_tugs) <= max_tugs:
            final_start_time = max(latest_arrival_among_selected, a_s)
            if final_start_time <= b_s:
                # Double check planning horizon
                if final_start_time + problem_state['task_service_time'][t_idx] <= problem_state['planning_horizon']:
                    # Create the operator
                    operator = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=final_start_time
                    )
                    return operator, algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
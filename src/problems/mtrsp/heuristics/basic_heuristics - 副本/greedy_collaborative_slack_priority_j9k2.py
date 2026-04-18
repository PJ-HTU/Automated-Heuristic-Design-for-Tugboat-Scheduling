from src.problems.mtrsp.components import *
import math
import random

def greedy_collaborative_slack_priority_j9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 (low differentiation) suggests that standard greedy or 
    density-based heuristics struggle to differentiate between tasks that require 
    multiple tugboats vs. those that can be done alone. 
    
    This heuristic focuses on:
    1. Identifying unassigned tasks with the tightest 'global slack' (time window vs. travel time).
    2. Prioritizing tasks with high horsepower requirements (multi-tugboat collaboration).
    3. Selecting the most fuel-efficient combination of tugboats that are currently available.
    """
    
    # 1. Extract environment information
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel_used = problem_state.get('get_tugboat_fuel_used')
    
    # 2. Rank tasks by a combination of slack and horsepower intensity
    # Instance #31 often has many tasks with similar windows; we break ties using HP intensity.
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        
        # Priority Score: Tight windows and high HP requirements first
        # We use a small epsilon for window width to avoid division by zero
        score = hp_req / (window_width + 0.5)
        task_scores.append((score, t_id))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Try to schedule the highest priority task
    for _, t_id in task_scores:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find feasible tugboats for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            arrival = compute_arrival_time(k, t_id)
            # Check time window feasibility
            if arrival <= task_tw_upper[t_idx]:
                start_time = max(arrival, task_tw_lower[t_idx])
                
                # Check fuel feasibility (approximate check)
                current_fuel = get_tugboat_fuel_used(k)
                # Max fuel capacity
                if current_fuel < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    candidate_tugs.append({
                        'id': k,
                        'arrival': arrival,
                        'start_time': start_time,
                        'hp': tug_hp[k]
                    })
        
        if not candidate_tugs:
            continue
            
        # Sort tugboats by arrival time to minimize idle time
        candidate_tugs.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        # Greedy selection of tugboats to meet HP requirement
        for tug in candidate_tugs:
            if len(selected_tugs) < max_tugs:
                selected_tugs.append(tug['id'])
                current_hp += tug['hp']
                latest_arrival = max(latest_arrival, tug['arrival'])
                
                if current_hp >= req_hp:
                    # Found a valid group
                    final_start_time = max(latest_arrival, task_tw_lower[t_idx])
                    
                    # Double check time window for the whole group
                    if final_start_time <= task_tw_upper[t_idx]:
                        # Success! Return the operator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            start_time=final_start_time
                        ), algorithm_data
            else:
                break
                
    # If no task can be feasibly appended
    return None, algorithm_data
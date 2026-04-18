from src.problems.mtrsp.components import *
import numpy as np

def opportunistic_synergy_greedy_v3x8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 suggests a landscape where tasks have high overlap in time windows 
    but varying horsepower requirements. This heuristic focuses on 'Opportunistic Synergy':
    1. It prioritizes tasks that are nearing their deadline (latest start time).
    2. For collaborative tasks, it selects a 'Lead Tugboat' (most efficient/nearest) and 
       'Support Tugboats' (smallest available HP that satisfies the remaining requirement).
    3. It uses a custom scoring function that balances fuel efficiency with task urgency.
    """
    
    # 1. Get current state information
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 2. Extract task and tugboat parameters
    task_windows_upper = problem_state['task_time_window_upper']
    task_windows_lower = problem_state['task_time_window_lower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    best_candidate = None
    min_score = float('inf')

    # 3. Evaluate unassigned tasks
    # We sort unassigned tasks by their deadline to prioritize urgency
    sorted_tasks = sorted(unassigned_tasks, key=lambda t: task_windows_upper[t-1])

    for task_id in sorted_tasks:
        idx = task_id - 1
        min_req_hp = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Calculate tugboat suitability for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            
            # Feasibility check: can tugboat reach task before deadline?
            earliest_start = max(arrival_time, task_windows_lower[idx])
            if earliest_start > task_windows_upper[idx]:
                continue
                
            # Check fuel capacity (heuristic check)
            current_fuel = problem_state['get_tugboat_fuel_used'](k)
            # Estimated fuel for this task
            travel_time = arrival_time - state['current_time']
            est_fuel = (tug_beta[k] * tug_hp[k] * travel_time) + (tug_alpha[k] * tug_hp[k] * task_service_times[idx])
            
            if current_fuel + est_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue
            
            tugboat_candidates.append({
                'id': k,
                'arrival': arrival_time,
                'start': earliest_start,
                'hp': tug_hp[k],
                'fuel_inc': est_fuel
            })
            
        if not tugboat_candidates:
            continue

        # Try to find a combination of tugboats that satisfies HP requirement
        # Sort candidates by start time and then fuel efficiency (HP * alpha)
        tugboat_candidates.sort(key=lambda x: (x['start'], x['fuel_inc']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start'])
            
            if current_hp >= min_req_hp:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # If HP requirement met
        if current_hp >= min_req_hp:
            # Scoring: Urgency weight + Fuel weight
            # Instance #31 Benefit: Focus on tasks that utilize multiple tugs efficiently
            urgency = (task_windows_upper[idx] - latest_arrival)
            fuel_cost = sum(tug_hp[k] * tug_alpha[k] * task_service_times[idx] for k in selected_tugs)
            
            # Normalized score (Lower is better)
            # We favor tasks that finish earlier and consume less fuel
            score = (latest_arrival * 0.7) + (fuel_cost * 0.001) - (urgency * 0.1)
            
            if score < min_score:
                min_score = score
                best_candidate = (selected_tugs, task_id, latest_arrival)

    # 4. Return the operator
    if best_candidate:
        tugs, tid, start = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=start), algorithm_data
    
    return None, algorithm_data
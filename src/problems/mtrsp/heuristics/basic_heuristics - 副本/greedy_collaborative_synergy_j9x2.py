from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_synergy_j9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31 characterized by low differentiation.
    This heuristic focuses on 'Collaborative Synergy' - prioritizing tasks that 
    require multiple tugboats but have tight time windows, while matching 
    tugboat horsepower precisely to minimize fuel waste.
    
    It uses a scoring function that balances:
    1. Time window urgency (Earliest Start Time)
    2. Horsepower efficiency (Minimizing excess HP)
    3. Spatial proximity (Travel time from current tugboat locations)
    """
    
    # 1. Extract necessary data from problem_state
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    
    best_candidate = None
    best_score = float('inf')

    # 2. Iterate through unassigned tasks to find the most 'synergistic' one
    for task_id in unassigned_tasks:
        # Task index in 0-indexed lists
        idx = task_id - 1
        
        req_hp = task_min_hp[idx]
        max_allowed_tugs = task_max_tugs[idx]
        tw_start = task_tw_lower[idx]
        tw_end = task_tw_upper[idx]
        
        # Identify feasible tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, task_id)
            earliest_start = max(arrival_time, tw_start)
            
            # Check basic time feasibility
            if earliest_start <= tw_end:
                # Check fuel feasibility (rough estimate)
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    tugboat_candidates.append({
                        'id': k,
                        'earliest_start': earliest_start,
                        'hp': tug_hp[k]
                    })
        
        if not tugboat_candidates:
            continue
            
        # Sort tugboats by their earliest availability for this task
        tugboat_candidates.sort(key=lambda x: x['earliest_start'])
        
        # Try to find a valid subset of tugboats to satisfy HP requirements
        # We use a greedy selection: nearest tugboats first
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for tug in tugboat_candidates:
            if len(selected_tugs) >= max_allowed_tugs:
                break
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_arrival = max(max_arrival, tug['earliest_start'])
            
            if current_hp >= req_hp:
                break
        
        # If HP requirement satisfied
        if current_hp >= req_hp:
            # Scoring metric: 
            # Lower is better. 
            # Priority: 1. Time window start (urgency), 2. HP waste, 3. Travel overhead
            hp_waste = current_hp - req_hp
            time_urgency = tw_start
            wait_time = max_arrival - tw_start if max_arrival > tw_start else 0
            
            # Heuristic score tailored for Instance 31's density
            score = (time_urgency * 1.5) + (wait_time * 2.0) + (hp_waste / 500.0)
            
            if score < best_score:
                best_score = score
                best_candidate = {
                    'task_id': task_id,
                    'tugboat_ids': selected_tugs,
                    'start_time': max_arrival
                }

    # 3. Return the operator for the best candidate found
    if best_candidate:
        op = AppendTaskOperator(
            tugboat_ids=best_candidate['tugboat_ids'],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        )
        return op, algorithm_data

    return None, algorithm_data
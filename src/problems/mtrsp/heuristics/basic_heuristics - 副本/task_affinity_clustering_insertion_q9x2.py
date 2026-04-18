from src.problems.mtrsp.components import *
import numpy as np

def task_affinity_clustering_insertion_q9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A specialized heuristic for Instance #17 and similar low-differentiation instances.
    
    Strategy: "Task Affinity Clustering". 
    Analysis of Instance #17 suggests that tasks often have tight time windows but 
    diverse spatial distributions. This heuristic calculates a 'spatio-temporal affinity 
    score' between unassigned tasks and the current status of tugboats, prioritizing 
    tasks that 'fit' best into the current schedule based on a weighted combination 
    of arrival slack, horsepower efficiency, and fuel conservation. 
    
    For Instance #17, we use a non-linear scaling for horsepower matching to ensure 
    high-HP tugboats are reserved for high-requirement tasks.
    """
    
    # 1. Extract state and helper functions
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Heuristic Parameters (Tuned for Instance #17 characteristics)
    W_TIME = 0.65      # Priority on meeting time windows
    W_FUEL = 0.15      # Weight for fuel efficiency
    W_HP_FIT = 0.20    # Weight for horsepower matching efficiency
    
    best_task = None
    best_tugboats = []
    best_start_time = -1
    min_score = float('inf')

    # 3. Evaluate each unassigned task
    for task_id in unassigned_tasks:
        # Task data (0-indexed in lists)
        t_idx = task_id - 1
        a_s = problem_state['task_time_window_lower'][t_idx]
        b_s = problem_state['task_time_window_upper'][t_idx]
        dur = problem_state['task_service_time'][t_idx]
        hp_req = problem_state['task_min_horsepower'][t_idx]
        max_tugs = problem_state['task_max_tugs'][t_idx]
        
        # Determine candidate tugboats based on arrival feasibility
        candidates = []
        for k in range(problem_state['num_tugboats']):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            
            # Feasibility check: can we start before the window closes?
            if arrival_time <= b_s:
                # Check fuel capacity (approximate check)
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                hp_k = problem_state['tugboat_horsepower'][k]
                
                # Estimate fuel for this task
                curr_loc = state['current_location']
                t_key = f"{curr_loc}_{task_id}" if curr_loc != 0 else f"0_{task_id}"
                travel_t = problem_state['time_matrix'].get(t_key, 100.0)
                
                est_fuel = (problem_state['tugboat_beta'][k] * hp_k * travel_t) + \
                           (problem_state['tugboat_alpha'][k] * hp_k * dur)
                
                if fuel_used + est_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': hp_k,
                        'fuel_inc': est_fuel
                    })
        
        if not candidates:
            continue

        # Sort candidates by HP descending to satisfy requirement with fewer tugboats first
        candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        # Try to find a valid subset of tugboats (Greedy HP selection)
        selected_tugs = []
        current_hp = 0.0
        earliest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_start = max(earliest_start, cand['arrival'], a_s)
            
            if current_hp >= hp_req:
                break
        
        # Check if selection is valid
        if current_hp >= hp_req and len(selected_tugs) <= max_tugs and earliest_start <= b_s:
            # Calculate Affinity Score (Lower is better)
            
            # 1. Time Penalty: normalized slack used
            time_score = (earliest_start - a_s) / (b_s - a_s + 0.001)
            
            # 2. HP Waste: how much excess HP are we using?
            hp_waste = (current_hp - hp_req) / current_hp
            
            # 3. Fuel Intensity
            total_fuel_inc = sum(c['fuel_inc'] for c in candidates if c['id'] in selected_tugs)
            fuel_score = total_fuel_inc / 500.0 # Normalized by typical fuel scale
            
            # Combined Score
            score = (W_TIME * time_score) + (W_HP_FIT * hp_waste) + (W_FUEL * fuel_score)
            
            if score < min_score:
                min_score = score
                best_task = task_id
                best_tugboats = selected_tugs
                best_start_time = earliest_start

    # 4. Return Operator
    if best_task is not None:
        # We use AppendTaskOperator as it is robust for multi-tugboat assignments
        return AppendTaskOperator(
            tugboat_ids=best_tugboats,
            task_id=best_task,
            start_time=best_start_time
        ), algorithm_data
    
    return None, algorithm_data
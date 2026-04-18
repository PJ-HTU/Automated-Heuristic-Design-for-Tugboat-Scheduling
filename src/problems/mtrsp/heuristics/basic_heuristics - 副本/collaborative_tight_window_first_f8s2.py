from src.problems.mtrsp.components import *
import numpy as np
import math

def collaborative_tight_window_first_f8s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #18 characterized by low algorithmic differentiation.
    Strategy: "Collaborative Tight Window First"
    
    This heuristic addresses the bottleneck of collaborative tasks with tight time windows 
    by prioritizing tasks based on a composite score of 'tightness' and 'horsepower intensity'.
    It specifically looks for the best subset of tugboats that can satisfy the horsepower 
    requirement while minimizing the incremental fuel consumption and arrival delay.
    """
    # 1. Extract Input Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    T_s = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    
    # 2. Extract helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned = get_unassigned_tasks()
    if not unassigned:
        return None, algorithm_data

    # 3. Scoring mechanism to select the next task
    # Focus on tasks with small (b_s - current_time) and high horsepower requirements
    task_scores = []
    for t_id in unassigned:
        idx = t_id - 1
        window_width = b_s[idx] - a_s[idx]
        hp_req = task_min_hp[idx]
        # Urgency: tasks ending soon are prioritized
        urgency = 1.0 / (max(0.1, b_s[idx]))
        # Intensity: tasks requiring more tugboats/HP are harder to fit later
        intensity = hp_req / sum(tug_hp)
        
        score = (urgency * 0.7) + (intensity * 0.3)
        task_scores.append((score, t_id))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    best_op = None
    
    # Try the top candidates
    for _, task_id in task_scores[:5]:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arr_time = compute_arrival_time(k, task_id)
            start_time = max(arr_time, a_s[t_idx])
            
            # Feasibility check: Time window
            if start_time > b_s[t_idx]:
                continue
                
            # Feasibility check: Fuel
            # Estimate incremental fuel: travel to task + service
            tug_state = get_tugboat_state(k)
            curr_loc = tug_state['current_location']
            travel_key = f"{curr_loc}_{task_id}" if curr_loc != 0 else f"0_{task_id}"
            travel_time = time_matrix.get(travel_key, 100.0)
            
            inc_fuel = (beta_k[k] * tug_hp[k] * travel_time) + (alpha_k[k] * tug_hp[k] * T_s[t_idx])
            if get_tugboat_fuel_used(k) + inc_fuel > fuel_cap[k]:
                continue
            
            # Calculate a 'cost' for using this tugboat
            # (Wait time + Fuel impact)
            wait_time = start_time - arr_time
            cost = inc_fuel * 0.1 + (start_time * 5.0)
            
            tugboat_candidates.append({
                'id': k,
                'start_time': start_time,
                'hp': tug_hp[k],
                'cost': cost
            })
            
        if not tugboat_candidates:
            continue
            
        # Try to find a combination of tugboats that satisfies HP requirement
        # Sort by start_time (crucial for collaboration) then cost
        tugboat_candidates.sort(key=lambda x: (x['start_time'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    # Final check: can all tugboats in the group start at latest_start?
                    # (In this simplified logic, since latest_start >= all individual start_times, it is valid)
                    if latest_start <= b_s[t_idx]:
                        best_op = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_start
                        )
                        return best_op, algorithm_data
                break # Cannot satisfy with more tugs if this combo failed max_tugs
                
    # If no task could be scheduled, return None or a fallback
    return best_op, algorithm_data
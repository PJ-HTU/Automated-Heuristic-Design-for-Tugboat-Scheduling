from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_balanced_urgency_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Robust Balanced Urgency Heuristic.
    
    Improvements for Stability:
    1. Replaces non-linear urgency with a 'Slack-Ratio' that considers remaining time vs window.
    2. Introduces 'Horsepower Matching Penalty' to prevent high-capacity tugboats from 
       being wasted on low-requirement tasks.
    3. Normalizes travel and wait times by the average service duration to ensure 
       consistent scaling across instances.
    4. Implements a multi-criteria tie-breaker for tugboat selection.
    """
    
    # 1. Extract environment and state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    planning_horizon = problem_state['planning_horizon']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Dynamic Normalization Factors
    # Using service duration as the 'anchor' for time costs
    avg_service = sum(task_durations) / num_tasks
    avg_tw_width = problem_state.get('avg_time_window_width', avg_service)
    
    best_candidate = None
    min_global_score = float('inf')

    # Weights (Normalized)
    w_spatial = 1.2 / avg_service
    w_temporal = 0.8 / avg_service
    w_hp_waste = 0.5  # Penalty for using too much HP
    
    current_time_progress = problem_state.get('time_progress', 0.0)

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Urgency: How much of the window is left relative to the planning horizon
        # Slack = Latest Start - Earliest Possible Start (Current Time)
        slack = max(0.1, task_tw_upper[t_idx] - current_time_progress)
        urgency_factor = 1.0 / math.sqrt(slack + 0.5)
        
        potential_tugs = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            arrival_time = compute_arrival(k_id, task_id)
            
            # Feasibility: Time Window
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            # Feasibility: Planning Horizon
            finish_time = earliest_start + duration
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # Feasibility: Fuel
            current_fuel = get_fuel_used(k_id)
            curr_loc = state['current_location']
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            if curr_loc == 0:
                proj_fuel = travel_fuel + service_fuel + return_fuel
            else:
                old_ret_fuel = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0) * tug_beta[k_id] * tug_hp[k_id]
                proj_fuel = current_fuel - old_ret_fuel + travel_fuel + service_fuel + return_fuel
            
            if proj_fuel > tug_fuel_cap[k_id]:
                continue
                
            # Score Components
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            hp_share = req_hp / max_t
            # Penalty for using a tugboat with much more HP than the task's average requirement
            hp_waste = max(0, tug_hp[k_id] - hp_share) / max(1000, hp_share)
            
            tug_score = (w_spatial * travel_time) + (w_temporal * wait_time) + (w_hp_waste * hp_waste)
            
            potential_tugs.append({
                'id': k_id, 
                'score': tug_score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })
            
        if not potential_tugs:
            continue
            
        # Select tugboats that satisfy HP with minimal score impact
        potential_tugs.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            accumulated_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            if accumulated_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        # Final Task Selection logic
        if accumulated_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arrival, task_tw_lower[t_idx])
            # Aggregate task score: mean tug score adjusted by task urgency
            avg_tug_cost = sum(p['score'] for p in potential_tugs if p['id'] in selected_tugs) / len(selected_tugs)
            
            # Combine cost and urgency (subtract urgency to minimize total score)
            combined_task_score = avg_tug_cost - (2.0 * urgency_factor)
            
            if combined_task_score < min_global_score:
                min_global_score = combined_task_score
                best_candidate = (selected_tugs, task_id, final_start)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
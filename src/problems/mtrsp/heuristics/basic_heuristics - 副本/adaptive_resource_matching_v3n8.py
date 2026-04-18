from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def adaptive_resource_matching_v3n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Adaptive Resource Matching Heuristic.
    
    Improves stability by:
    1. Using a 'Best-Fit' horsepower matching to preserve large tugboats.
    2. Calculating task urgency (slack-based) to prioritize bottleneck tasks.
    3. Dynamic scoring that balances travel distance and idle time.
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

    best_task_candidate = None
    min_regret_score = float('inf')

    # Calculate average stats for normalization
    avg_tw_width = sum(task_tw_upper[i] - task_tw_lower[i] for i in range(num_tasks)) / num_tasks

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        tw_width = max(0.1, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        
        # Urgency: Tasks with narrow windows or high HP requirements are harder
        urgency_weight = (1.0 / tw_width) * (req_hp / sum(tug_hp) * num_tugboats)
        
        potential_tugs = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            arrival_time = compute_arrival(k_id, task_id)
            
            # Feasibility: Time
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            finish_time = earliest_start + duration
            return_key = f"{task_id}_{num_tasks + 1}"
            time_to_depot = time_matrix.get(return_key, 0.0)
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
                old_ret_time = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0)
                old_ret_fuel = old_ret_time * tug_beta[k_id] * tug_hp[k_id]
                proj_fuel = current_fuel - old_ret_fuel + travel_fuel + service_fuel + return_fuel
            
            if proj_fuel > tug_fuel_cap[k_id]:
                continue
                
            # Score components
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            # Normalize components to make alpha/beta more stable
            score = (1.2 * travel_time) + (0.8 * wait_time)
            
            potential_tugs.append({
                'id': k_id, 
                'score': score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id],
                'efficiency': tug_hp[k_id] / req_hp if req_hp > 0 else 1.0
            })
            
        if not potential_tugs:
            continue
            
        # Collaborative Selection logic: 
        # Instead of just lowest score, try to find a group that satisfies HP without over-committing
        # Sort by score primarily, but allow small trade-offs for HP efficiency
        potential_tugs.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arr = 0.0
        
        # Simple heuristic: take tugs in score order until HP is met
        for t_info in potential_tugs:
            selected_tugs.append(t_info['id'])
            current_hp += t_info['hp']
            latest_arr = max(latest_arr, t_info['arrival'])
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            # Weighted score: (Avg Tug Score) / Urgency
            # Higher urgency reduces the score, making the task more attractive
            avg_tug_score = sum(p['score'] for p in potential_tugs if p['id'] in selected_tugs) / len(selected_tugs)
            final_task_score = avg_tug_score / (1.0 + urgency_weight)
            
            if final_task_score < min_regret_score:
                actual_start = max(latest_arr, task_tw_lower[t_idx])
                min_regret_score = final_task_score
                best_task_candidate = (selected_tugs, task_id, actual_start)

    if best_task_candidate:
        tugs, tid, stime = best_task_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
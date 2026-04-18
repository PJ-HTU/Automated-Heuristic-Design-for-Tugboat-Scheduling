from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_slack_aware_matching_m2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved heuristic focusing on slack-based urgency and horsepower efficiency
    to reduce performance variance across diverse port instances.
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
    # Using local context (remaining tasks) rather than global instance stats where possible
    avg_service = sum(task_durations) / num_tasks
    
    best_candidate = None
    min_regret_score = float('inf')

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Slack-based Urgency: How much 'buffer' is left for this task
        # Low slack = High urgency
        task_horizon_limit = min(task_tw_upper[t_idx], planning_horizon - duration)
        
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
            return_key = f"{task_id}_{num_tasks + 1}"
            time_to_depot = time_matrix.get(return_key, 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # Feasibility: Fuel
            current_fuel = get_fuel_used(k_id)
            curr_loc = state['current_location']
            travel_to_task_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_fuel = travel_to_task_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            if curr_loc == 0:
                proj_fuel = travel_fuel + service_fuel + return_fuel
            else:
                old_ret_key = f"{curr_loc}_{num_tasks + 1}"
                old_ret_fuel = time_matrix.get(old_ret_key, 0.0) * tug_beta[k_id] * tug_hp[k_id]
                proj_fuel = current_fuel - old_ret_fuel + travel_fuel + service_fuel + return_fuel
            
            if proj_fuel > tug_fuel_cap[k_id]:
                continue
            
            # Cost Components
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            # HP Efficiency: Avoid using a 5000HP tug for a 1000HP task if possible
            hp_waste_ratio = tug_hp[k_id] / req_hp if tug_hp[k_id] >= req_hp else 1.0
            
            # Normalized score for this specific tugboat-task pair
            # Weighting travel and waiting equally, but penalizing HP mismatch
            tug_score = travel_to_task_time + (0.5 * wait_time) + (0.2 * hp_waste_ratio * avg_service)
            
            potential_tugs.append({
                'id': k_id, 
                'score': tug_score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id],
                'earliest_start': earliest_start
            })
            
        if not potential_tugs:
            continue
            
        # Collaborative Selection: Efficiency-weighted greedy
        # Sort by score primarily, then by HP to satisfy requirement with minimum tugs
        potential_tugs.sort(key=lambda x: (x['score'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arr = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arr = max(latest_arr, tug_info['arrival'])
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
        
        # Double check feasibility of the group
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arr, task_tw_lower[t_idx])
            if final_start <= task_tw_upper[t_idx]:
                # Task Urgency Metric: (How much time is left) / (Required time)
                # Lower slack means the task should be prioritized
                slack = task_tw_upper[t_idx] - final_start
                
                # Combined score: prioritize low slack and low resource cost
                # We use a small epsilon to avoid division by zero
                aggregate_resource_cost = sum(t['score'] for t in potential_tugs if t['id'] in selected_tugs)
                task_rank_score = aggregate_resource_cost * (1.0 + 1.0 / (slack + 0.5))
                
                if task_rank_score < min_regret_score:
                    min_regret_score = task_rank_score
                    best_candidate = (selected_tugs, task_id, final_start)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
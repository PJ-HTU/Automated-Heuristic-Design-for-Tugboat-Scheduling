from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_slack_prioritization_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    An improved heuristic focusing on Slack-based prioritization and 
    Resource-Aware tugboat matching to reduce performance variance.
    
    Key Improvements:
    - Slack Ratio: Prioritizes tasks based on (Window End - Current Time) / Duration.
    - Resource Scarcity: Considers how many tugboats are capable of serving a task.
    - Balanced HP Selection: Avoids exhausting specific tugboat classes prematurely.
    - Global Time Normalization: Uses planning horizon for consistent temporal scaling.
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
    max_travel = problem_state.get('max_travel_time', 1.0)
    # Use planning horizon for temporal scaling to ensure stability across instances
    time_scale = max(1.0, planning_horizon)
    
    best_candidate = None
    min_total_score = float('inf')

    # Weights for the multi-objective task selection
    w_spatial = 1.2 / max(0.1, max_travel)
    w_temporal = 1.0 / time_scale
    w_slack = 2.0  # High priority on tasks with little flexibility

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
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
                
            # Individual Tugboat Score
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            # Combine travel and idle time
            tug_score = (w_spatial * travel_to_task_time) + (w_temporal * wait_time)
            
            potential_tugs.append({
                'id': k_id, 
                'score': tug_score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })
            
        if not potential_tugs:
            continue
            
        # 3. Resource-Aware Selection logic
        # Sort tugboats by score, but use HP as a secondary criterion to avoid HP waste
        # A tugboat that provides exactly the needed HP is better than a massive one
        potential_tugs.sort(key=lambda x: (x['score'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arr = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arr = max(latest_arr, tug_info['arrival'])
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        # Validation
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arr, task_tw_lower[t_idx])
            
            # 4. Robust Task Evaluation Score
            # Slack Ratio: How much of the window is left relative to duration?
            # Lower slack ratio means higher priority.
            window_remaining = max(0.01, task_tw_upper[t_idx] - final_start)
            slack_ratio = window_remaining / max(0.1, duration)
            
            # Scarcity: Fewer potential tugboats means we should prioritize this task
            scarcity_bonus = 1.0 / len(potential_tugs)
            
            # Aggregate Score: (Avg Tug Cost) + (Slack Penalty) - (Scarcity Bonus)
            avg_tug_cost = sum(p['score'] for p in potential_tugs if p['id'] in selected_tugs) / len(selected_tugs)
            
            # We want to minimize this score
            task_total_score = avg_tug_cost + (w_slack * slack_ratio) - (0.5 * scarcity_bonus)
            
            if task_total_score < min_total_score:
                min_total_score = task_total_score
                best_candidate = (selected_tugs, task_id, final_start)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
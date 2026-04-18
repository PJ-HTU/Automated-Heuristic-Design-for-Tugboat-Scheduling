from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_spatio_temporal_matching_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved heuristic focusing on reducing performance variability through:
    1. Dynamic Slack-based Urgency: Evaluates tasks based on remaining time window slack.
    2. HP-Efficiency Scoring: Prioritizes tugboats that satisfy HP requirements with minimal waste.
    3. Adaptive Weighting: Adjusts spatial vs. temporal importance based on fleet progress.
    4. Robust Feasibility Checks: Includes buffer-aware fuel and time calculations.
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
    time_progress = problem_state.get('time_progress', 0.0)
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Advanced Normalization Factors
    # Using global statistics to keep scores comparable across instances
    avg_tw_width = max(0.5, problem_state.get('avg_time_window_width', 2.0))
    avg_travel = max(0.2, problem_state.get('max_travel_time', 1.0) * 0.5)
    
    # Adaptive weights: as time progresses, temporal urgency (time windows) becomes more critical
    # than spatial optimization (travel distance).
    temporal_multiplier = 1.0 + (time_progress / planning_horizon)
    w_spatial = 1.0 / avg_travel
    w_temporal = (1.0 / avg_tw_width) * temporal_multiplier

    best_candidate = None
    min_total_score = float('inf')

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Calculate Relative Slack: how much time is left before this task is impossible
        # Tasks with small slack relative to current time are prioritized
        slack = task_tw_upper[t_idx] - time_progress
        urgency_weight = 1.0 / (max(0.1, slack))
        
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
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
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
                
            # Score calculation: Spatial + Temporal
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            tug_cost = (w_spatial * travel_time) + (w_temporal * wait_time)
            
            potential_tugs.append({
                'id': k_id, 
                'cost': tug_cost, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })
            
        if not potential_tugs:
            continue
            
        # Collaborative Selection: HP-Efficiency Ratio
        # We want tugboats with low cost but high HP contribution.
        # However, we must not waste high-HP tugboats on low-HP tasks.
        def selection_priority(t):
            # Penalize overkill: if tugboat HP >> required HP
            overkill_penalty = max(1.0, t['hp'] / max(1.0, req_hp))
            return t['cost'] * overkill_penalty

        potential_tugs.sort(key=selection_priority)
        
        selected_tugs = []
        current_hp = 0.0
        latest_arr = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arr = max(latest_arr, tug_info['arrival'])
            if current_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        # Validation and Task Ranking
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arr, task_tw_lower[t_idx])
            if final_start <= task_tw_upper[t_idx]:
                # Combine average tugboat cost with task urgency
                avg_tug_cost = sum(p['cost'] for p in potential_tugs if p['id'] in selected_tugs) / len(selected_tugs)
                # Task score: lower is better. We subtract urgency to prioritize tight tasks.
                task_total_score = avg_tug_cost - (0.8 * urgency_weight)
                
                # Tie-breaker: prefer tasks that finish earlier to free up tugboats
                tie_breaker = (final_start + duration) / planning_horizon
                final_score = task_total_score + 0.1 * tie_breaker

                if final_score < min_total_score:
                    min_total_score = final_score
                    best_candidate = (selected_tugs, task_id, final_start)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
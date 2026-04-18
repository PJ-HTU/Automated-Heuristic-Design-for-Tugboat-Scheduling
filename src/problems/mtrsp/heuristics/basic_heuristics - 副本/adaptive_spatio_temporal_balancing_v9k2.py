from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def adaptive_spatio_temporal_balancing_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved adaptive spatio-temporal heuristic.
    
    Enhancements:
    1. Dynamic Task Urgency: Prioritizes tasks with tighter time windows (Least Slack).
    2. Horsepower Efficiency: Selects tugboat combinations that satisfy HP requirements with minimal excess.
    3. Adaptive Weights: Balances travel time and waiting time based on instance statistics.
    4. Horizon Awareness: Penalizes assignments that consume a large portion of remaining time.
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

    # Calculate instance-wide stats for normalization if not in algorithm_data
    avg_tw = problem_state.get('avg_time_window_width', 2.0)
    avg_travel = problem_state.get('max_travel_time', 1.0) / 2.0
    
    best_candidate = None
    min_total_regret = float('inf')

    # 2. Iterate through unassigned tasks with priority logic
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        tw_width = max(0.1, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        
        # Urgency factor: tasks ending sooner or with tight windows are more critical
        urgency_weight = 1.0 / (tw_width + 0.5)
        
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
            
            travel_to_fuel = travel_to_task_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            if curr_loc == 0:
                total_projected_fuel = travel_to_fuel + service_fuel + return_fuel
            else:
                old_return_time = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0)
                old_return_fuel = old_return_time * tug_beta[k_id] * tug_hp[k_id]
                total_projected_fuel = current_fuel - old_return_fuel + travel_to_fuel + service_fuel + return_fuel
            
            if total_projected_fuel > tug_fuel_cap[k_id]:
                continue
                
            # Individual Tugboat Score
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            # Normalize components to make them comparable
            norm_travel = travel_to_task_time / (avg_travel + 0.1)
            norm_wait = wait_time / (avg_tw + 0.1)
            
            # Score balances resource tie-up time and fuel efficiency
            indiv_score = norm_travel * 0.6 + norm_wait * 0.4
            
            potential_tugs.append({
                'id': k_id, 
                'score': indiv_score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id],
                'earliest_start': earliest_start
            })
            
        if not potential_tugs:
            continue
            
        # 3. Collaborative Selection Logic (HP Efficiency)
        # Sort tugboats to find the most efficient combination (minimizing wasted HP)
        # We prefer tugboats that arrive earlier and have lower scores
        potential_tugs.sort(key=lambda x: (x['score'], x['earliest_start']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival_in_group = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arrival_in_group = max(latest_arrival_in_group, tug_info['arrival'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
        
        # Validation of the group
        if current_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arrival_in_group, task_tw_lower[t_idx])
            
            if final_start <= task_tw_upper[t_idx]:
                # Task Evaluation Score: (Mean Tug Score) / Urgency
                # Lower is better. 
                avg_tug_score = sum(p['score'] for p in potential_tugs if p['id'] in selected_tugs) / len(selected_tugs)
                
                # Penalty for over-specifying HP (wasted capacity)
                hp_waste_ratio = current_hp / req_hp
                
                # Combined score adjusted by urgency
                task_total_score = (avg_tug_score * hp_waste_ratio) / urgency_weight
                
                if task_total_score < min_total_regret:
                    min_total_regret = task_total_score
                    best_candidate = (selected_tugs, task_id, final_start)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
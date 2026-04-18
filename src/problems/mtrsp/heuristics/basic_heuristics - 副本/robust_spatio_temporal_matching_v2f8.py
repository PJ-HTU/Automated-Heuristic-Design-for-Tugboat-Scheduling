from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_spatio_temporal_matching_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved heuristic focusing on reducing performance variance through:
    1. Dynamic Slack-based Urgency (replaces static time-window urgency).
    2. Multi-criteria Tugboat Selection (balances score with HP efficiency).
    3. Look-ahead Fuel Awareness (penalizes assignments that deplete tugboat range).
    4. Robust Normalization using current solution progress.
    """
    
    # 1. Extract environment and state
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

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
    
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']

    # 2. Adaptive Normalization Factors
    # Using a mix of instance stats and current progress to normalize costs
    max_travel = max(0.1, problem_state.get('max_travel_time', 1.0))
    avg_tw = max(0.1, problem_state.get('avg_time_window_width', 1.0))
    
    best_candidate = None
    min_task_regret_score = float('inf')

    # 3. Task Evaluation
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Dynamic Urgency: How much 'slack' is left relative to current time
        # Tasks closer to their deadline relative to now are prioritized
        slack = max(0.01, task_tw_upper[t_idx] - time_progress)
        urgency_weight = 1.0 / math.sqrt(slack)

        potential_tugs = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            arrival_time = compute_arrival(k_id, task_id)
            
            # Feasibility Checks
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            finish_time = earliest_start + duration
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # Fuel Feasibility
            current_fuel = get_fuel_used(k_id)
            curr_loc = state['current_location']
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            # Projected fuel calculation with depot return logic
            if curr_loc == 0:
                proj_total_fuel = travel_fuel + service_fuel + return_fuel
            else:
                old_ret_fuel = time_matrix.get(f"{curr_loc}_{num_tasks+1}", 0.0) * tug_beta[k_id] * tug_hp[k_id]
                proj_total_fuel = current_fuel - old_ret_fuel + travel_fuel + service_fuel + return_fuel
            
            if proj_total_fuel > tug_fuel_cap[k_id]:
                continue
            
            # Scoring Tug-Task compatibility
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            spatial_cost = travel_time / max_travel
            temporal_cost = wait_time / avg_tw
            
            # HP Efficiency: Prefer using tugboats whose HP is close to req_hp if single, 
            # or simply avoid using high-HP tugs for low-HP tasks.
            hp_waste_factor = tug_hp[k_id] / max(1.0, req_hp)
            
            tug_score = spatial_cost + temporal_cost + (0.2 * hp_waste_factor)
            
            potential_tugs.append({
                'id': k_id,
                'score': tug_score,
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })

        if not potential_tugs:
            continue

        # 4. Collaborative Selection (Greedy with HP Efficiency)
        # Sort by score, but use HP as a tie-breaker to preserve larger tugs
        potential_tugs.sort(key=lambda x: (x['score'], x['hp']))
        
        selected_tugs = []
        temp_hp = 0.0
        latest_arrival = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            temp_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            if temp_hp >= req_hp or len(selected_tugs) >= max_t:
                break
        
        # Final validation and global task scoring
        if temp_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arrival, task_tw_lower[t_idx])
            if final_start <= task_tw_upper[t_idx]:
                # Combine tug scores and subtract urgency weight
                avg_tug_score = sum(t['score'] for t in potential_tugs if t['id'] in selected_tugs) / len(selected_tugs)
                # The smaller the task_score, the better the candidate
                task_score = avg_tug_score - (0.5 * urgency_weight)
                
                if task_score < min_task_regret_score:
                    min_task_regret_score = task_score
                    best_candidate = (selected_tugs, task_id, final_start)

    # 5. Return Operator
    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
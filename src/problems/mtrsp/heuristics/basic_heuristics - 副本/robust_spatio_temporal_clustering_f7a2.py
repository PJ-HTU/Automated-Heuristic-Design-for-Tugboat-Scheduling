from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def robust_spatio_temporal_clustering_f7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved Spatio-temporal clustering heuristic with strict feasibility enforcement.
    
    Fixes:
    - Fuel capacity verification (including return trip).
    - Planning horizon constraints.
    - Strict horsepower and max tugboat limits.
    - Robust handling of sparse time matrices.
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

    best_candidate = None
    min_clustering_score = float('inf')

    # Heuristic Parameters
    alpha_spatial = 0.5 
    beta_temporal = 0.5 

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        potential_tugs = []
        
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            arrival_time = compute_arrival(k_id, task_id)
            
            # 1. Time Window & Planning Horizon Check
            # Earliest start is max of arrival and window opening
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            finish_time = earliest_start + duration
            # Must return to depot within planning horizon
            return_key = f"{task_id}_{num_tasks + 1}"
            time_to_depot = time_matrix.get(return_key, 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # 2. Fuel Capacity Check
            # Current fuel + travel to task + service + travel to depot
            current_fuel = get_fuel_used(k_id)
            
            curr_loc = state['current_location']
            travel_to_task_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_to_fuel = travel_to_task_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            # Calculate what the total fuel WOULD be if we took this task
            # Note: get_fuel_used already includes the return trip from the PREVIOUS last task.
            # We need to subtract the old return trip and add the new segment + new return trip.
            if curr_loc == 0:
                total_projected_fuel = travel_to_fuel + service_fuel + return_fuel
            else:
                old_return_time = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0)
                old_return_fuel = old_return_time * tug_beta[k_id] * tug_hp[k_id]
                total_projected_fuel = current_fuel - old_return_fuel + travel_to_fuel + service_fuel + return_fuel
            
            if total_projected_fuel > tug_fuel_cap[k_id]:
                continue
                
            # 3. Calculate Score
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            score = (alpha_spatial * travel_to_task_time) + (beta_temporal * wait_time)
            potential_tugs.append({
                'id': k_id, 
                'score': score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })
            
        if not potential_tugs:
            continue
            
        # Sort by score (best fit first)
        potential_tugs.sort(key=lambda x: x['score'])
        
        # 4. Collaborative Selection Logic
        selected_tugs = []
        total_hp = 0.0
        latest_arrival = 0.0
        
        for tug_info in potential_tugs:
            selected_tugs.append(tug_info['id'])
            total_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            
            if total_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
        
        # Final validation of the group
        if total_hp >= req_hp and len(selected_tugs) <= max_t:
            # Score for the task is the average score of selected tugboats
            avg_score = sum(p['score'] for p in potential_tugs if p['id'] in selected_tugs) / len(selected_tugs)
            
            if avg_score < min_clustering_score:
                # Double check start time feasibility for the whole group
                final_start_time = max(latest_arrival, task_tw_lower[t_idx])
                if final_start_time <= task_tw_upper[t_idx]:
                    min_clustering_score = avg_score
                    best_candidate = (selected_tugs, task_id, final_start_time)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
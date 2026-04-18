from src.problems.mtrsp.components import *
import math
import numpy as np
from typing import List, Dict, Union, Tuple

def resource_aware_bottleneck_v3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Resource-Aware Bottleneck-First (RABF) Heuristic.
    
    This heuristic focuses on 'Opportunity Cost' and 'Bottleneck Management':
    1. Prioritizes tasks with limited feasible tugboat assignments (bottlenecks).
    2. Penalizes using high-HP tugboats for low-HP tasks specifically when 
       high-HP tasks are still unassigned (Resource Affinity).
    3. Minimizes 'Sync-Gap' - the time difference between collaborative tugboats.
    """
    
    # Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    # 1. Global Context: Identify remaining high-HP demand
    remaining_high_hp_tasks = [tid for tid in unassigned if task_min_hp[tid-1] > np.mean(tug_hp)]
    high_hp_pressure = len(remaining_high_hp_tasks) / len(unassigned) if unassigned else 0

    # 2. Evaluate Task Feasibility and Bottleneck Status
    task_candidates = []
    for tid in unassigned:
        t_idx = tid - 1
        feasible_tugs = []
        
        for kid in range(num_tugboats):
            arr = compute_arrival(kid, tid, current_sol)
            if arr <= task_tw_upper[t_idx]:
                # Quick fuel check
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                key_to = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
                travel_time = time_matrix.get(key_to, 0)
                return_time = time_matrix.get(f"{tid}_{num_tasks + 1}", 0)
                
                fuel_req = (problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[t_idx] +
                            problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_time))
                
                if get_fuel_used(kid, current_sol) + fuel_req <= tug_fuel_cap[kid]:
                    feasible_tugs.append({
                        'id': kid,
                        'arrival': arr,
                        'hp': tug_hp[kid],
                        'travel': travel_time
                    })
        
        if not feasible_tugs:
            continue
            
        # Bottleneck score: Tasks with fewer feasible tugs get higher priority
        bottleneck_score = 1.0 / (len(feasible_tugs) + 1)
        task_candidates.append({
            'id': tid,
            'feasible_tugs': feasible_tugs,
            'bottleneck': bottleneck_score
        })

    if not task_candidates:
        return None, algorithm_data

    # 3. Decision Scoring
    best_op_params = None
    min_total_cost = float('inf')

    for task_info in task_candidates:
        tid = task_info['id']
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Sort tugs by a mix of arrival and resource affinity
        potential_tugs = task_info['feasible_tugs']
        for tug in potential_tugs:
            # Resource Affinity: Penalize high-HP tugs on low-HP tasks if high-HP tasks exist
            affinity_penalty = 0
            if tug['hp'] > req_hp * 1.5 and high_hp_pressure > 0.3:
                affinity_penalty = (tug['hp'] - req_hp) / 1000.0
            
            # Spatial cost normalized by horizon
            spatial_cost = tug['travel'] / planning_horizon
            
            tug['selection_score'] = spatial_cost + affinity_penalty

        potential_tugs.sort(key=lambda x: x['selection_score'])
        
        # Try to form the best fleet for this task
        selected_tugs = []
        current_hp = 0
        arrivals = []
        
        for tug in potential_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            arrivals.append(tug['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_t:
                    # Calculate synchronization gap
                    latest_arr = max(arrivals)
                    sync_gap = sum(latest_arr - a for a in arrivals) / len(selected_tugs)
                    
                    # Final scoring for this task-fleet combination
                    # We want: High bottleneck, Low sync gap, Early start
                    start_time = max(latest_arr, task_tw_lower[t_idx])
                    
                    # Normalized score components
                    time_score = start_time / planning_horizon
                    sync_score = sync_gap / planning_horizon
                    
                    # Task weight: subtract bottleneck to prioritize it
                    combined_score = time_score + 0.5 * sync_score - 1.2 * task_info['bottleneck']
                    
                    if combined_score < min_total_cost:
                        min_total_cost = combined_score
                        best_op_params = (selected_tugs, tid, float(start_time))
                break
        
    if best_op_params:
        tugs, tid, stime = best_op_params
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
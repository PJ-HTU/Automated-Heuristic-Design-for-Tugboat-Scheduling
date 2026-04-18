from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_balanced_sync_h3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Improved Robust Balanced Synchronization Heuristic.
    
    Enhancements:
    1. Dynamic normalization of task scores to handle varying instance scales.
    2. HP-efficiency matching to prevent wasting high-power tugboats on minor tasks.
    3. Fuel-aware and fleet-balanced tugboat selection.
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
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    # 1. Dynamic Scoring with Normalization
    # Collect raw metrics for normalization to reduce instance-specific variance
    raw_metrics = []
    for tid in unassigned:
        idx = tid - 1
        tw_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        earliest_start = task_tw_lower[idx]
        raw_metrics.append((tid, tw_width, hp_req, earliest_start))
    
    # Get bounds for normalization
    avg_tw = problem_state.get('avg_time_window_width', 1.0)
    max_hp = max(task_min_hp) if task_min_hp else 1.0
    horizon = problem_state.get('planning_horizon', 24.0)

    scored_tasks = []
    for tid, tw, hp, start in raw_metrics:
        # Normalize metrics between 0 and 1
        norm_urgency = start / horizon
        norm_tightness = 1.0 - (tw / (avg_tw * 2 + 0.1))
        norm_hp = hp / max_hp
        
        # Composite score: lower is higher priority
        # Weights: 0.5 (Time window start), 0.3 (Tightness), 0.2 (HP requirement)
        score = (norm_urgency * 0.5) + (max(0, norm_tightness) * 0.3) - (norm_hp * 0.2)
        scored_tasks.append((tid, score))
    
    # Sort tasks by priority score
    scored_tasks.sort(key=lambda x: x[1])
    
    # 2. Candidate Evaluation and Selection
    for target_task_id, _ in scored_tasks:
        idx = target_task_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        tugboat_candidates = []
        for kid in range(num_tugboats):
            arrival_time = compute_arrival_time(kid, target_task_id, current_sol)
            possible_start = max(arrival_time, task_tw_lower[idx])
            
            if possible_start <= task_tw_upper[idx]:
                current_fuel = get_tugboat_fuel_used(kid, current_sol)
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                
                # Precise fuel check
                key_to = f"{loc_from}_{target_task_id}" if loc_from != 0 else f"0_{target_task_id}"
                travel_time = time_matrix.get(key_to, 0.0)
                key_return = f"{target_task_id}_{num_tasks + 1}"
                return_dist_time = time_matrix.get(key_return, 0.0)
                
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_dist_time)
                
                if current_fuel + service_fuel + transit_fuel <= tug_fuel_cap[kid]:
                    # Efficiency metric: penalize tugboats that are too powerful for the task 
                    # but prioritize those that arrive early
                    fuel_ratio = current_fuel / tug_fuel_cap[kid]
                    tugboat_candidates.append({
                        'id': kid,
                        'arrival': arrival_time,
                        'hp': tug_hp[kid],
                        'fuel_ratio': fuel_ratio
                    })
        
        if not tugboat_candidates:
            continue
            
        # 3. Balanced Subset Selection (Knapsack-like heuristic)
        # Sort primarily by arrival time, secondarily by HP efficiency (smaller HP first if arrivals are close)
        tugboat_candidates.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        current_hp_sum = 0
        latest_arrival = 0
        
        # Try to build the smallest fleet that satisfies the requirement
        for cand in tugboat_candidates:
            # If we already have enough tugs but haven't reached HP, or need more
            if len(selected_tugs) < max_tugs_allowed:
                selected_tugs.append(cand['id'])
                current_hp_sum += cand['hp']
                latest_arrival = max(latest_arrival, cand['arrival'])
                
                if current_hp_sum >= min_hp_needed:
                    final_start_time = max(latest_arrival, task_tw_lower[idx])
                    if final_start_time <= task_tw_upper[idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task_id,
                            start_time=final_start_time
                        ), algorithm_data
                    else:
                        # If this combination is too late, reset and try next task
                        break
            else:
                break
                
    return None, algorithm_data
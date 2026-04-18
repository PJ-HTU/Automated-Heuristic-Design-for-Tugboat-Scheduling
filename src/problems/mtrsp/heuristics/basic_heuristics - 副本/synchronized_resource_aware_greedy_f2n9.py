from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def synchronized_resource_aware_greedy_f2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    An improved collaborative heuristic that reduces performance variance by using 
    normalized scoring and resource-efficient tugboat matching.
    
    Strategy: "Resource-Aware Synchronized Assignment"
    1. Uses normalized urgency and resource intensity to rank tasks.
    2. Selects tugboat subsets that minimize the 'wasted' horsepower and fleet idle time.
    3. Implements more robust fuel checking including the return trip to depot.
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

    # 1. Dynamic Task Scoring
    # Calculate bounds for normalization to handle different instance scales
    max_tw_start = max(task_tw_lower) if task_tw_lower else 1.0
    max_hp_req = max(task_min_hp) if task_min_hp else 1.0
    
    scored_tasks = []
    for tid in unassigned:
        idx = tid - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        
        # Normalized components (0 to 1)
        norm_start = task_tw_lower[idx] / max_tw_start
        norm_urgency = tw_width / problem_state.get('planning_horizon', 24.0)
        norm_hp = hp_req / max_hp_req
        
        # Composite score: Priority to early, tight, and high-HP tasks
        # Weights are balanced to prevent one factor from dominating across instances
        score = (norm_start * 0.5) + (norm_urgency * 0.3) - (norm_hp * 0.2)
        scored_tasks.append((tid, score))
    
    # Sort tasks by priority score (ascending)
    scored_tasks.sort(key=lambda x: x[1])
    
    # 2. Evaluate Task Assignments
    for target_task_id, _ in scored_tasks:
        idx = target_task_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        tugboat_candidates = []
        for kid in range(num_tugboats):
            arrival_time = compute_arrival_time(kid, target_task_id, current_sol)
            possible_start = max(arrival_time, task_tw_lower[idx])
            
            if possible_start <= task_tw_upper[idx]:
                # Robust Fuel Check
                current_fuel = get_tugboat_fuel_used(kid, current_sol)
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                
                key_to = f"{loc_from}_{target_task_id}" if loc_from != 0 else f"0_{target_task_id}"
                travel_time = time_matrix.get(key_to, 0.0)
                
                key_return = f"{target_task_id}_{num_tasks + 1}"
                return_time = time_matrix.get(key_return, 0.0)
                
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_time)
                
                if current_fuel + service_fuel + transit_fuel <= tug_fuel_cap[kid]:
                    # Efficiency metric: penalize large tugs for small tasks and late arrivals
                    efficiency_score = (possible_start * 1.5) + (tug_hp[kid] / max_hp_req)
                    tugboat_candidates.append({
                        'id': kid,
                        'arrival': arrival_time,
                        'start': possible_start,
                        'hp': tug_hp[kid],
                        'efficiency': efficiency_score
                    })
        
        if not tugboat_candidates:
            continue
            
        # 3. Collaborative Subset Selection
        # Sort candidates by efficiency to preserve high-HP tugboats for high-HP tasks
        tugboat_candidates.sort(key=lambda x: x['efficiency'])
        
        selected_tugs = []
        current_hp_sum = 0
        latest_arrival = 0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp_sum += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            # If requirement met, check constraints
            if current_hp_sum >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    final_start = max(latest_arrival, task_tw_lower[idx])
                    if final_start <= task_tw_upper[idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task_id,
                            start_time=final_start
                        ), algorithm_data
                break # Stop adding tugs if we hit HP requirement but failed constraints
                
    return None, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_sync_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #17 and similar low-differentiation instances.
    
    Strategy: "Collaborative Synchronization with Temporal Tightness"
    1. Identifies tasks with high horsepower requirements that MUST be collaborative.
    2. Prioritizes tasks based on a composite score of:
       - Time window tightness (urgency)
       - Proximity to the current 'frontier' of the tugboat fleet
       - Horsepower efficiency (using the smallest combination of tugboats to meet requirements)
    3. Uses a look-ahead mechanism to ensure selected tugboats don't violate fuel constraints
       while maintaining fleet synchronization.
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

    # 1. Scoring unassigned tasks
    scored_tasks = []
    for tid in unassigned:
        idx = tid - 1
        # Urgency: Width of time window
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Resource intensity: HP requirement
        hp_req = task_min_hp[idx]
        
        # Calculate earliest possible start across all tugboats to estimate "readiness"
        earliest_arrivals = []
        for kid in range(num_tugboats):
            arr = compute_arrival_time(kid, tid, current_sol)
            earliest_arrivals.append(arr)
        
        best_arrival = min(earliest_arrivals)
        # Score: Lower is better (earlier window, tighter window, higher HP priority)
        score = task_tw_lower[idx] * 0.6 + tw_width * 0.3 + (1.0 / (hp_req + 1)) * 0.1
        scored_tasks.append((tid, score))
    
    # Sort tasks by priority score
    scored_tasks.sort(key=lambda x: x[1])
    
    # 2. Try to assign the best task
    for target_task_id, _ in scored_tasks:
        idx = target_task_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for kid in range(num_tugboats):
            arrival_time = compute_arrival_time(kid, target_task_id, current_sol)
            # Possible start time for this specific tugboat
            possible_start = max(arrival_time, task_tw_lower[idx])
            
            # Check feasibility: Time window and fuel
            if possible_start <= task_tw_upper[idx]:
                # Check fuel (rough estimate: current + travel to task + service + return to depot)
                current_fuel = get_tugboat_fuel_used(kid, current_sol)
                # Travel to task fuel
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                key_to = f"{loc_from}_{target_task_id}" if loc_from != 0 else f"0_{target_task_id}"
                travel_time = time_matrix.get(key_to, 0)
                
                # Return to depot fuel
                key_return = f"{target_task_id}_{num_tasks + 1}"
                return_time = time_matrix.get(key_return, 0)
                
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_time)
                
                if current_fuel + service_fuel + transit_fuel <= tug_fuel_cap[kid]:
                    tugboat_candidates.append({
                        'id': kid,
                        'arrival': arrival_time,
                        'start': possible_start,
                        'hp': tug_hp[kid]
                    })
        
        if not tugboat_candidates:
            continue
            
        # 3. Find the optimal subset of tugboats to satisfy HP requirement
        # Sort candidates by arrival time to minimize waiting and maximize synchronization
        tugboat_candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp_sum = 0
        latest_arrival = 0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp_sum += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            # Check if we met requirements
            if current_hp_sum >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Final check on start time with the synchronized fleet
                    final_start_time = max(latest_arrival, task_tw_lower[idx])
                    if final_start_time <= task_tw_upper[idx]:
                        # Success! Create the operator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task_id,
                            start_time=final_start_time
                        ), algorithm_data
                break # Cannot add more tugs or already reached limit
                
    # Fallback: if no collaborative task can be scheduled, return None to signal end of construction or use another heuristic
    return None, algorithm_data
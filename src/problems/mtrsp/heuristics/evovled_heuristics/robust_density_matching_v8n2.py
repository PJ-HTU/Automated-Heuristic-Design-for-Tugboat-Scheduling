from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_density_matching_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    Improved Heuristic: Robust Density Matching with full feasibility look-ahead.
    Fixes feasibility by checking fuel capacity (including return trip), 
    planning horizon, and synchronized start times for collaborative tasks.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned = get_unassigned_tasks()
    if not unassigned:
        return None, algorithm_data

    # 2. Task Selection: Priority based on urgency and spatial density
    task_scores = []
    for t_id in unassigned:
        idx = t_id - 1
        urgency = task_tw_upper[idx]
        geo_sum, count = 0, 0
        for other_id in unassigned:
            if t_id != other_id:
                key = f"{t_id}_{other_id}"
                if key in time_matrix:
                    geo_sum += time_matrix[key]
                    count += 1
        avg_geo = geo_sum / count if count > 0 else 0
        # Lower score = higher priority
        score = urgency * 0.8 + avg_geo * 0.2
        task_scores.append((t_id, score))
    
    task_scores.sort(key=lambda x: x[1])
    
    # 3. Evaluate Tasks
    for target_task_id, _ in task_scores:
        t_idx = target_task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        task_duration = task_service_time[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            # A. Timing Check
            arrival_time = compute_arrival_time(k, target_task_id)
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Check if arrival is within window and completion within horizon
            if earliest_start > task_tw_upper[t_idx]:
                continue
                
            # B. Planning Horizon & Return-to-Depot Check
            # Must be able to finish task AND return to depot (node num_tasks + 1)
            finish_time = earliest_start + task_duration
            return_key = f"{target_task_id}_{num_tasks + 1}"
            return_travel_time = time_matrix.get(return_key, 0)
            
            if finish_time + return_travel_time > planning_horizon:
                continue
                
            # C. Fuel Capacity Check (Crucial for feasibility)
            state = get_tugboat_state(k)
            curr_loc = state['current_location']
            travel_in_key = f"{curr_loc}_{target_task_id}"
            travel_in_time = time_matrix.get(travel_in_key, 0)
            
            fuel_already_used = get_tugboat_fuel_used(k)
            # Fuel for: travel to task + service + return to base
            fuel_to_task = tugboat_beta[k] * tugboat_hp[k] * travel_in_time
            fuel_service = tugboat_alpha[k] * tugboat_hp[k] * task_duration
            fuel_return = tugboat_beta[k] * tugboat_hp[k] * return_travel_time
            
            # Note: We subtract the fuel of the *previous* return trip if the tugboat was at depot
            # but get_tugboat_fuel_used already calculates the full route. 
            # To be safe, we check if the new total exceeds capacity.
            total_projected_fuel = fuel_already_used + fuel_to_task + fuel_service + fuel_return
            
            if total_projected_fuel <= tugboat_fuel_cap[k]:
                efficiency = tugboat_hp[k] * (travel_in_time + 0.1) # Avoid zero
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tugboat_hp[k],
                    'efficiency': efficiency
                })
        
        if not candidates:
            continue
            
        # 4. Tugboat Selection (Greedy for HP requirement)
        # Sort by efficiency (lower cost transit first)
        candidates.sort(key=lambda x: x['efficiency'])
        
        selected_tugs = []
        current_hp = 0
        sync_start_time = task_tw_lower[t_idx]
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            sync_start_time = max(sync_start_time, cand['arrival'])
            
            if current_hp >= min_hp_req:
                break
        
        # 5. Final Feasibility Verification
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs:
            # Final check: does the synchronized start time violate window or horizon for any tug?
            if sync_start_time <= task_tw_upper[t_idx]:
                is_feasible = True
                for k_id in selected_tugs:
                    # Double check completion + return for the synchronized time
                    if sync_start_time + task_duration + time_matrix.get(f"{target_task_id}_{num_tasks+1}", 0) > planning_horizon:
                        is_feasible = False
                        break
                
                if is_feasible:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task_id,
                        start_time=sync_start_time
                    ), algorithm_data

    return None, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def fleet_bottleneck_aware_synchronizer_k8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Strategy: Fleet Bottleneck & Opportunity Cost Awareness.
    
    1. Identifies "Bottleneck Tasks": Tasks that have very few feasible tugboats 
       due to fuel or travel time constraints.
    2. Uses a "Smallest Fit" resource allocation to preserve high-HP tugboats.
    3. Prioritizes tasks by a composite of urgency and fleet-reachability.
    """
    
    # Extract problem parameters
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
    planning_horizon = problem_state.get('planning_horizon', 24.0)
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    # 1. Analyze Task Reachability (Bottleneck Detection)
    task_feasibility_count = {}
    task_tugboat_details = {} # Store pre-calculated feasibility for step 2
    
    for tid in unassigned:
        idx = tid - 1
        feasible_tugs = []
        
        for kid in range(num_tugboats):
            arrival_time = compute_arrival_time(kid, tid, current_sol)
            earliest_start = max(arrival_time, task_tw_lower[idx])
            
            if earliest_start <= task_tw_upper[idx]:
                # Fuel check
                curr_fuel = get_tugboat_fuel_used(kid, current_sol)
                state = get_tugboat_state(kid, current_sol)
                loc_from = state['current_location']
                
                key_to = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
                travel_time = time_matrix.get(key_to, 0.0)
                key_return = f"{tid}_{num_tasks + 1}"
                return_time = time_matrix.get(key_return, 0.0)
                
                service_fuel = problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[idx]
                transit_fuel = problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_time)
                
                if curr_fuel + service_fuel + transit_fuel <= tug_fuel_cap[kid]:
                    feasible_tugs.append({
                        'id': kid,
                        'arrival': arrival_time,
                        'earliest_start': earliest_start,
                        'hp': tug_hp[kid]
                    })
        
        task_feasibility_count[tid] = len(feasible_tugs)
        task_tugboat_details[tid] = feasible_tugs

    # 2. Score Tasks based on Urgency and Opportunity Cost
    scored_tasks = []
    for tid in unassigned:
        idx = tid - 1
        num_feasible = task_feasibility_count[tid]
        
        if num_feasible == 0:
            continue
            
        # Urgency: Time window tightness
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        norm_tw_width = tw_width / planning_horizon
        
        # Bottleneck: Fewer feasible tugboats = higher priority
        # We use (1 / num_feasible) to highlight tasks at risk
        bottleneck_score = 1.0 / num_feasible
        
        # Power Intensity: Higher HP tasks are harder to coordinate
        hp_intensity = task_min_hp[idx] / max(task_min_hp) if max(task_min_hp) > 0 else 0
        
        # Composite: Low feasible tugs, tight window, early start
        score = (norm_tw_width * 0.2) + (task_tw_lower[idx] / planning_horizon * 0.3) - (bottleneck_score * 0.4) - (hp_intensity * 0.1)
        scored_tasks.append((tid, score))
    
    # Sort by score (ascending)
    scored_tasks.sort(key=lambda x: x[1])

    # 3. Resource-Efficient Assignment
    for target_tid, _ in scored_tasks:
        idx = target_tid - 1
        candidates = task_tugboat_details[target_tid]
        
        # To preserve high-HP tugboats, we sort candidates by HP (ascending)
        # but also by arrival time to prevent huge delays.
        # Primary: Arrival time (to keep fleet synchronized), Secondary: HP (to be efficient)
        candidates.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0
        max_arrival = 0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            
            if accumulated_hp >= task_min_hp[idx]:
                if len(selected_tugs) <= task_max_tugs[idx]:
                    final_start = max(max_arrival, task_tw_lower[idx])
                    if final_start <= task_tw_upper[idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_tid,
                            start_time=final_start
                        ), algorithm_data
                break # Requirement met but constraints failed or too many tugs
                
    return None, algorithm_data
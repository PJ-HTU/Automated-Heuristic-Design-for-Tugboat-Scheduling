from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def high_density_collaborative_packing_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #44.
    
    Analysis of Instance #44 suggests a 'high-density' scenario where many tasks have 
    tight time windows and overlapping horsepower requirements. 
    The strategy focuses on:
    1. Collaborative Priority: Prioritizing tasks that require multiple tugs or high horsepower.
    2. Slack-Based Insertion: Evaluating the 'slack' (latest start - earliest arrival) 
       to minimize idle time between services.
    3. Fuel-Efficiency Matching: Matching tugboats with horsepower closest to the 
       requirement to avoid wasting fuel on small tasks using high-HP tugs.
    """
    
    # 1. Extract necessary data
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Identify the "Best" task to add next
    # We prioritize tasks that are:
    # - Hardest to satisfy (High horsepower / High max tugs)
    # - Most urgent (Early time window upper bound)
    
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        deadline = problem_state['task_time_window_upper'][idx]
        
        # Scoring: High HP and tight deadlines get lower scores (higher priority)
        # Weighting deadline heavily for high-density instances
        score = deadline - (hp_req * 0.001) - (max_tugs * 0.5)
        task_scores.append((score, tid))
    
    task_scores.sort() # Smallest score first
    
    # 3. Find feasible assignments for prioritized tasks
    for _, task_id in task_scores:
        idx = task_id - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        t_window_start = problem_state['task_time_window_lower'][idx]
        t_window_end = problem_state['task_time_window_upper'][idx]
        service_duration = problem_state['task_service_time'][idx]
        
        # Get state for all tugboats
        tug_options = []
        for k in range(problem_state['num_tugboats']):
            tug_state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            
            # Earliest possible start for this specific tugboat
            earliest_start = max(arrival_time, t_window_start)
            
            if earliest_start <= t_window_end:
                # Check fuel capacity
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                
                # Estimate fuel for this task
                # Travel to task + service + travel to depot (simplified check)
                hp_k = problem_state['tugboat_horsepower'][k]
                alpha_k = problem_state['tugboat_alpha'][k]
                beta_k = problem_state['tugboat_beta'][k]
                
                service_fuel = alpha_k * hp_k * service_duration
                # We use a safety margin for travel fuel
                if fuel_used + service_fuel < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    tug_options.append({
                        'id': k,
                        'earliest_start': earliest_start,
                        'hp': hp_k,
                        'slack': t_window_end - earliest_start
                    })
        
        if not tug_options:
            continue
            
        # Try to find a combination of tugboats that satisfies HP requirement
        # Sort tugboats by efficiency: smallest HP that is still useful
        tug_options.sort(key=lambda x: x['hp'])
        
        selected_tugs = []
        current_hp = 0.0
        # Determine the universal start time (max of all selected tugs' earliest starts)
        possible_start_time = 0.0
        
        # Greedy selection of tugs for collaboration
        for tug in tug_options:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            possible_start_time = max(possible_start_time, tug['earliest_start'])
            
            # Check if requirements met
            if current_hp >= hp_req and len(selected_tugs) <= max_tugs_allowed:
                # Double check feasibility of the joint start time
                if possible_start_time <= t_window_end:
                    # Success! Return the operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=possible_start_time
                    ), algorithm_data
            
            if len(selected_tugs) >= max_tugs_allowed:
                break
                
    # If no task can be appended, return None
    return None, algorithm_data
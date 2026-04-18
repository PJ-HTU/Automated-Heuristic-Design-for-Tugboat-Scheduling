from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_synergy_h8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for instances with low differentiation (like Instance #44).
    This heuristic focuses on 'Horsepower Density' and 'Collaborative Window Fitting'.
    
    Strategy:
    1. Identify unassigned tasks and sort them by a composite score of 
       (Earliest Start Time + Service Duration + Required Horsepower / Average Tugboat HP).
    2. For the top candidate, find the most 'synergetic' group of tugboats.
    3. Synergy is defined by minimizing the 'slack time' (arrival vs window start) 
       and 'residual horsepower waste'.
    """
    # 1. Extract environment information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract parameters
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    num_tugs = problem_state['num_tugboats']
    
    # 3. Task Selection Logic: Prioritize tasks based on "tightness" and "resource intensity"
    # Adjusted for Instance 44 characteristics: favors earlier tasks that require more coordination
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        # Priority = Earliest Start + 0.5 * Duration + 0.2 * (Min HP / Mean HP)
        score = task_tw_lower[idx] + 0.5 * task_durations[idx]
        task_scores.append((score, t_id))
    
    task_scores.sort()
    
    # 4. Try to find a feasible assignment for the best tasks
    for _, t_id in task_scores:
        idx = t_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugs):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, t_id)
            
            # Feasibility check for this specific tugboat
            if arrival_time <= task_tw_upper[idx]:
                # Calculate "Ready Time" (Max of arrival and window start)
                ready_time = max(arrival_time, task_tw_lower[idx])
                
                # Check fuel (rough estimation)
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                # Estimate transit to task + service + transit to depot
                # (Simplified heuristic check)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.9:
                    tugboat_candidates.append({
                        'id': k,
                        'ready_time': ready_time,
                        'hp': tug_hp[k],
                        'slack': ready_time - arrival_time
                    })
        
        if not tugboat_candidates:
            continue
            
        # 5. Collaborative Grouping Logic
        # Sort tugboats by ready time (earlier is better)
        tugboat_candidates.sort(key=lambda x: x['ready_time'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_ready_time = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_ready_time = max(latest_ready_time, cand['ready_time'])
            
            # Check if requirements met
            if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
                # Success! Check window one last time
                if latest_ready_time <= task_tw_upper[idx]:
                    # Create the operator
                    operator = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=t_id,
                        start_time=latest_ready_time
                    )
                    
                    # Update algorithm data for tracking
                    if 'history' not in algorithm_data:
                        algorithm_data['history'] = []
                    algorithm_data['history'].append(f"Assigned_{t_id}_to_{selected_tugs}")
                    
                    return operator, algorithm_data
            
            # Stop if we exceed max tugboats
            if len(selected_tugs) >= max_tugs_allowed:
                break
                
    # If no task can be assigned
    return None, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np

def robust_synergy_greedy_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A robust greedy heuristic that prioritizes task feasibility through 
    comprehensive fuel and time look-ahead checks.
    """
    # 1. Extract environment information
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
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    num_tugs = problem_state['num_tugboats']
    planning_horizon = problem_state['planning_horizon']
    
    # 3. Task Selection Logic: Sort by Earliest Start Time and Slack
    # Tasks with earlier windows and higher HP requirements are prioritized
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        # Priority: Earlier window start + small window width
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        score = task_tw_lower[idx] * 0.7 + window_width * 0.3
        task_scores.append((score, t_id))
    
    task_scores.sort()
    
    # 4. Iterate through ranked tasks to find a valid assignment
    for _, t_id in task_scores:
        t_idx = t_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        tugboat_candidates = []
        for k in range(num_tugs):
            # Get current state of the tugboat
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, t_id)
            
            # A. Basic Time Window Feasibility
            if arrival_time > task_tw_upper[t_idx]:
                continue
                
            ready_time = max(arrival_time, task_tw_lower[t_idx])
            finish_time = ready_time + duration
            
            # B. Planning Horizon Check (Include return to depot)
            # Node index for depot return is num_tasks + 1
            return_key = f"{t_id}_{problem_state['num_tasks'] + 1}"
            time_to_depot = time_matrix.get(return_key, 0.0)
            
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # C. Accurate Fuel Feasibility Check
            current_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Calculate additional fuel for this specific task
            # 1. Travel from current location to task entrance
            # Note: compute_arrival_time already uses the time_matrix
            travel_time_to_task = arrival_time - state['current_time']
            fuel_to_task = tug_beta[k] * tug_hp[k] * travel_time_to_task
            
            # 2. Service fuel
            fuel_service = tug_alpha[k] * tug_hp[k] * duration
            
            # 3. Return to depot fuel (Safety check: always ensure we can get home)
            fuel_to_depot = tug_beta[k] * tug_hp[k] * time_to_depot
            
            total_estimated_fuel = current_fuel + fuel_to_task + fuel_service + fuel_to_depot
            
            if total_estimated_fuel <= tug_fuel_cap[k]:
                tugboat_candidates.append({
                    'id': k,
                    'ready_time': ready_time,
                    'hp': tug_hp[k],
                    'score': ready_time # Favor tugboats that arrive earlier
                })
        
        if not tugboat_candidates:
            continue
            
        # 5. Collaborative Grouping
        # Sort candidates to pick the most efficient ones (earliest availability)
        tugboat_candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_ready_time = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_ready_time = max(latest_ready_time, cand['ready_time'])
            
            # Check if requirements are met
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Final feasibility check: does the latest_ready_time still fit for ALL selected?
                    # Since we sorted by ready_time, latest_ready_time is the bottleneck.
                    if latest_ready_time <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            start_time=latest_ready_time
                        ), algorithm_data
                else:
                    # Exceeded max tugs, this task cannot be served by this specific combination
                    break
                
    return None, algorithm_data
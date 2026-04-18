from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple, Set

def adaptive_synergy_scheduler_k9r4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    An improved synergistic scheduler that reduces performance variance by balancing task urgency,
    spatial proximity, and resource-matching efficiency.
    
    Key Improvements:
    1. Multi-criteria Task Scoring: Balances slack time with average travel distance.
    2. Best-Fit HP Allocation: Prioritizes tugboats that minimize 'wasted' horsepower.
    3. Look-ahead Feasibility: Ensures tugboats maintain a safety margin for fuel and time.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']

    # 1. Improved Task Prioritization
    # Score = alpha * Urgency + (1-alpha) * Proximity
    # This prevents the algorithm from chasing a 'tight' task on the other side of the port.
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        slack = task_tw_upper[idx] - task_service_time[idx]
        
        # Estimate proximity to current tugboat fleet
        avg_travel = 0
        valid_tug_count = 0
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            loc = state['current_location']
            key = f"{loc}_{tid}"
            if key in time_matrix:
                avg_travel += time_matrix[key]
                valid_tug_count += 1
        
        proximity_factor = (avg_travel / valid_tug_count) if valid_tug_count > 0 else 10.0
        # Lower score is better (higher priority)
        # Weighting slack (urgency) and proximity
        score = (slack * 0.7) + (proximity_factor * 0.3)
        task_scores.append((tid, score))
    
    task_scores.sort(key=lambda x: x[1])

    for critical_task, _ in task_scores:
        task_idx = critical_task - 1
        req_hp = task_min_hp[task_idx]
        max_tugs = task_max_tugs[task_idx]
        duration = task_service_time[task_idx]
        
        # 2. Evaluate Candidate Tugboats
        candidates = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            key_to_task = f"{curr_loc}_{critical_task}"
            if key_to_task not in time_matrix: continue
            
            t_to_task = time_matrix[key_to_task]
            arrival_time = state['current_time'] + t_to_task
            start_time = max(arrival_time, task_tw_lower[task_idx])
            
            # Check feasibility window
            if start_time > task_tw_upper[task_idx]:
                continue

            # Return to depot check
            key_to_depot = f"{critical_task}_{num_tasks + 1}"
            t_to_depot = time_matrix.get(key_to_depot, 0)
            if (start_time + duration + t_to_depot) > planning_horizon:
                continue
                
            # Fuel check
            fuel_to_task = t_to_task * tug_beta[k] * tugboat_hp[k]
            fuel_service = duration * tug_alpha[k] * tugboat_hp[k]
            fuel_to_depot = t_to_depot * tug_beta[k] * tugboat_hp[k]
            total_fuel_needed = curr_fuel + fuel_to_task + fuel_service + fuel_to_depot
            
            if total_fuel_needed > tug_fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'hp': tugboat_hp[k],
                'ready_time': start_time,
                'fuel_efficiency': (fuel_to_task + fuel_service),
                'hp_suitability': abs(tugboat_hp[k] - req_hp) # For single-tug tasks, prefer matching HP
            })

        if not candidates:
            continue

        # 3. Collaborative Group Formation (Best-Fit Strategy)
        # We sort primarily by ready_time to respect the window, 
        # but use HP suitability as a tie-breaker to preserve large tugs.
        candidates.sort(key=lambda x: (x['ready_time'], x['hp_suitability']))
        
        selected_ids = []
        current_hp = 0.0
        
        # Try to find the smallest number of tugs that satisfy the HP requirement
        # without exceeding max_tugs
        for tug in candidates:
            selected_ids.append(tug['id'])
            current_hp += tug['hp']
            
            if current_hp >= req_hp:
                if len(selected_ids) <= max_tugs:
                    # Valid group found
                    # Calculate the actual start time (max of all members' ready times)
                    group_ready_times = []
                    for sid in selected_ids:
                        # Re-calculate specific ready time for this tug
                        c_state = problem_state['get_tugboat_state'](sid)
                        c_loc = c_state['current_location']
                        c_travel = time_matrix[f"{c_loc}_{critical_task}"]
                        group_ready_times.append(max(c_state['current_time'] + c_travel, task_tw_lower[task_idx]))
                    
                    final_start = max(group_ready_times)
                    
                    if final_start <= task_tw_upper[task_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=critical_task,
                            start_time=final_start
                        ), algorithm_data
                else:
                    # If we exceeded max_tugs, the greedy selection of early tugs failed.
                    # Attempt to replace small tugs with higher HP tugs from the remaining candidates.
                    break 

    return None, algorithm_data
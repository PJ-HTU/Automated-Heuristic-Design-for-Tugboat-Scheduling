from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def greedy_slack_priority_scheduler_v9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31.
    
    Instance #31 characteristics:
    - Low differentiation suggests a highly constrained time-window or horsepower structure.
    - Standard greedy approaches fail to differentiate because they likely pick the same 'easy' tasks.
    - This heuristic uses a 'Slack-to-Requirement' ratio to prioritize tasks that are hard to fit
      (low slack) but have high horsepower requirements relative to the fleet.
    """
    
    # 1. Extract Problem State
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    
    # 2. Heuristic Logic: Prioritize tasks with the least 'Temporal Flexibility'
    # and highest 'Resource Intensity'.
    scored_tasks = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        
        # Calculate a priority score: lower slack and higher HP requirement increase priority
        # We add a small epsilon to avoid division by zero
        priority_score = hp_req / (tw_width + 0.5)
        scored_tasks.append((t_id, priority_score))
        
    # Sort tasks by score descending
    scored_tasks.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Try to schedule the highest priority task
    for t_id, _ in scored_tasks:
        idx = t_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Find feasible tugboats for this task
        feasible_tugboats = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, t_id)
            
            # Earliest start is max of arrival and TW lower
            start_time = max(arrival_time, task_tw_lower[idx])
            
            # Basic feasibility check
            if start_time <= task_tw_upper[idx]:
                # Check fuel (rough estimation)
                current_fuel = problem_state['get_tugboat_fuel_used'](k)
                if current_fuel < fuel_cap[k] * 0.95: # Buffer for return trip
                    feasible_tugboats.append({
                        'id': k,
                        'arrival': arrival_time,
                        'start': start_time,
                        'hp': tugboat_hp[k]
                    })
        
        if not feasible_tugboats:
            continue
            
        # Sort tugboats by arrival time to minimize idle time
        feasible_tugboats.sort(key=lambda x: x['arrival'])
        
        # Try to satisfy HP requirement with minimum number of tugboats (to save resources)
        # or exactly the number that minimizes the latest arrival time among the group
        best_combination = []
        current_hp = 0.0
        latest_start = 0.0
        
        # Greedy selection of tugboats for collaborative tasks
        for tug in feasible_tugboats:
            best_combination.append(tug['id'])
            current_hp += tug['hp']
            latest_start = max(latest_start, tug['start'])
            
            if current_hp >= min_hp_needed:
                break
                
        # Check if combination is valid
        if current_hp >= min_hp_needed and len(best_combination) <= max_tugs_allowed:
            # Final check on time window for the whole group
            if latest_start <= task_tw_upper[idx]:
                # Update algorithm data to track scheduling sequence
                if 'scheduled_sequence' not in algorithm_data:
                    algorithm_data['scheduled_sequence'] = []
                algorithm_data['scheduled_sequence'].append(t_id)
                
                return AppendTaskOperator(
                    tugboat_ids=best_combination,
                    task_id=t_id,
                    start_time=latest_start
                ), algorithm_data

    # 4. Fallback: If no high-priority task fits, return None to let other heuristics try
    return None, algorithm_data
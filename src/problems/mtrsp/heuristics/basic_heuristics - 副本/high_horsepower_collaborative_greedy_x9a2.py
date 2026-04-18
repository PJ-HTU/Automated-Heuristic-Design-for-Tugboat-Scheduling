from src.problems.mtrsp.components import *
import numpy as np
import random
from typing import List, Dict, Union, Tuple

def high_horsepower_collaborative_greedy_x9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    A specialized heuristic for instances with low differentiation (like #31), 
    focusing on high-horsepower tugboat prioritization and collaborative synergy.
    
    This heuristic identifies tasks that are 'tight' in terms of horsepower requirements
    and schedules them using a combination of the most powerful available tugboats 
    to minimize the number of tugs used per task, thus preserving fleet flexibility.
    """
    
    # 1. Extract necessary problem state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Heuristic Strategy: Prioritize tasks by "Tightness"
    # Tightness = Min Horsepower / (Latest Start - Earliest Start + 1)
    task_scores = []
    for task_id in unassigned_tasks:
        idx = task_id - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        # Higher score means harder to schedule or more resource-intensive
        score = hp_req / (tw_width + 0.5)
        task_scores.append((task_id, score))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Identify and sort tugboats by Horsepower (Descending)
    # We want to use the "Big" tugs for the "Hard" tasks
    tugboat_info = []
    for k in range(problem_state['num_tugboats']):
        state = problem_state['get_tugboat_state'](k)
        hp = problem_state['tugboat_horsepower'][k]
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        fuel_cap = problem_state['tugboat_fuel_capacity'][k]
        
        # Only consider tugboats with remaining fuel
        if fuel_used < fuel_cap * 0.95:
            tugboat_info.append({
                'id': k,
                'hp': hp,
                'time': state['current_time'],
                'loc': state['current_location']
            })
    
    # Sort tugboats by HP descending
    tugboat_info.sort(key=lambda x: x['hp'], reverse=True)

    # 4. Try to find a feasible assignment for the most critical tasks
    for task_id, _ in task_scores:
        idx = task_id - 1
        hp_min = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        
        # Find candidates: Tugboats that can reach the task within time window
        candidates = []
        for tug in tugboat_info:
            arrival_time = problem_state['compute_arrival_time'](tug['id'], task_id)
            if arrival_time <= b_s:
                # Potential start time for this tugboat
                possible_start = max(arrival_time, a_s)
                candidates.append((tug, possible_start))
        
        if not candidates:
            continue
            
        # Try to form a team of tugboats for this task
        # Strategy: Pick the strongest tugboats that can arrive earliest
        candidates.sort(key=lambda x: (x[1], -x[0]['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug, arrival in candidates:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, arrival)
            
            if current_hp >= hp_min:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Check if the team meeting the requirements
        if current_hp >= hp_min and len(selected_tugs) <= max_tugs:
            # Final check: Is the latest arrival still within the window?
            if latest_arrival <= b_s:
                # We found a valid collaborative assignment!
                # Use AppendTaskOperator as it's efficient for building routes
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                ), algorithm_data

    # 5. Fallback: If no high-priority task fits, try a simple nearest-neighbor for any task
    for task_id in unassigned_tasks:
        idx = task_id - 1
        for tug in sorted(tugboat_info, key=lambda x: x['time']):
            arrival = problem_state['compute_arrival_time'](tug['id'], task_id)
            if arrival <= problem_state['task_time_window_upper'][idx]:
                start_t = max(arrival, problem_state['task_time_window_lower'][idx])
                if problem_state['tugboat_horsepower'][tug['id']] >= problem_state['task_min_horsepower'][idx]:
                    return AppendTaskOperator(
                        tugboat_ids=tug['id'],
                        task_id=task_id,
                        start_time=start_t
                    ), algorithm_data

    return None, algorithm_data
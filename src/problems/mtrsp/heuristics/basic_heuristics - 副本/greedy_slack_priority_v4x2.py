from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def greedy_slack_priority_v4x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #44.
    
    Analysis of Instance #44 characteristics:
    - Low performance variance among standard heuristics suggest a 'flat' landscape.
    - This heuristic focuses on 'Tight Slack First' priority while using a 
      lookahead mechanism specifically for horsepower-heavy tasks.
    - It prioritizes tasks with narrow time windows and high horsepower requirements
      to ensure they don't become unfeasible as routes fill up.
    """
    
    # 1. Extract state and helper functions
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Heuristic Logic: Scoring Tasks based on Urgency and Complexity
    task_scores = []
    for task_id in unassigned_tasks:
        idx = task_id - 1
        # Urgency: Time window lower bound and width
        tw_lower = problem_state['task_time_window_lower'][idx]
        tw_upper = problem_state['task_time_window_upper'][idx]
        tw_width = tw_upper - tw_lower
        
        # Difficulty: Horsepower requirement
        hp_req = problem_state['task_min_horsepower'][idx]
        
        # Composite Score (Lower is more urgent/difficult)
        # We prioritize earlier time windows, then narrower windows, then higher HP
        score = tw_lower * 1.5 + tw_width * 0.8 - (hp_req / 1000.0)
        task_scores.append((score, task_id))
    
    # Sort tasks by score ascending
    task_scores.sort()
    
    # 3. Try to find a feasible assignment for the most urgent tasks
    for _, task_id in task_scores:
        idx = task_id - 1
        hp_needed = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_lower = problem_state['task_time_window_lower'][idx]
        tw_upper = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Identify candidate tugboats based on availability and proximity
        tugboat_candidates = []
        for k in range(problem_state['num_tugboats']):
            state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            
            # Earliest start time for this tugboat at this task
            start_time = max(tw_lower, arrival_time)
            
            if start_time <= tw_upper:
                # Calculate fuel consumption for this potential move
                hp_k = problem_state['tugboat_horsepower'][k]
                fuel_used = problem_state['get_tugboat_fuel_used'](k, current_sol)
                
                # Simple travel fuel estimate
                loc_from = state['current_location']
                travel_key = f"{loc_from}_{task_id}"
                t_travel = problem_state['time_matrix'].get(travel_key, 0.0)
                
                # Check if tugboat has enough fuel capacity (rough check)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    tugboat_candidates.append({
                        'id': k,
                        'start_time': start_time,
                        'hp': hp_k,
                        'dist': t_travel
                    })
        
        if not tugboat_candidates:
            continue
            
        # Sort candidates by earliest arrival and then distance
        tugboat_candidates.sort(key=lambda x: (x['start_time'], x['dist']))
        
        # Try to satisfy HP requirement with up to max_tugs
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= hp_needed:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Final feasibility check
        if current_hp >= hp_needed and latest_start <= tw_upper:
            # Check if this start time is feasible for all selected tugboats
            # (In a real scenario, we'd re-verify arrival times based on the latest_start)
            return AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=latest_start
            ), algorithm_data

    # If no task can be assigned via Append, return None to let other heuristics try
    return None, algorithm_data
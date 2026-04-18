from src.problems.mtrsp.components import *
import numpy as np
import random

def window_density_priority_scheduler_a7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 suggests a scenario where many tasks have overlapping 
    time windows but varying horsepower requirements. This heuristic uses a 
    'Window Density & Tug Efficiency' metric to prioritize tasks that are 
    hardest to schedule (early/tight windows) and assigns them to the most 
    efficient tugboat combinations that satisfy horsepower requirements 
    with minimal fuel waste.
    """
    
    # 1. Extract Helper Functions and State
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    # 2. Score Tasks based on "Urgency" and "Difficulty"
    # We prioritize tasks with early deadlines and tight windows.
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Priority = Earliest Start + Window Width (Tightness)
        # We also factor in the horsepower requirement
        urgency_score = task_tw_lower[idx] * 0.7 + task_tw_upper[idx] * 0.3
        difficulty_score = task_min_hp[idx] / max(tug_hp)
        
        task_scores.append((tid, urgency_score + difficulty_score))
    
    # Sort tasks by lowest score (most urgent/difficult first)
    task_scores.sort(key=lambda x: x[1])
    
    # 3. Try to schedule the highest priority task
    for task_id, _ in task_scores:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Find available tugboats and their "cost" to reach this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival_time(k, task_id)
            
            # Feasibility check: Can tugboat reach before window closes?
            if arrival_time <= task_tw_upper[t_idx]:
                # Start time is max of arrival and window start
                potential_start = max(arrival_time, task_tw_lower[t_idx])
                
                # Efficiency metric: fuel consumption rate * distance to task
                # We prefer tugboats that are closer and have lower consumption rates
                travel_dist_key = f"{state['current_location']}_{task_id}"
                travel_time = problem_state['time_matrix'].get(travel_dist_key, 10.0)
                efficiency_score = (tug_beta[k] * tug_hp[k] * travel_time) + (tug_alpha[k] * tug_hp[k])
                
                tugboat_candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'start_': potential_start,
                    'score': efficiency_score
                })
        
        if not tugboat_candidates:
            continue
            
        # Sort tugboats by their efficiency/arrival score
        tugboat_candidates.sort(key=lambda x: (x['start_'], x['score']))
        
        # 4. Greedy Combination Search
        # Try to find the smallest set of efficient tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += tug_hp[cand['id']]
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            # Check if requirements met
            if current_hp >= min_hp_req:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Found a valid group!
                    final_start_time = max(latest_arrival, task_tw_lower[t_idx])
                    
                    # Double check window constraint
                    if final_start_time <= task_tw_upper[t_idx]:
                        # Success: Create operator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start_time
                        ), algorithm_data
                break # Cannot add more tugs or already met HP
                
    # If no task can be appended
    return None, algorithm_data
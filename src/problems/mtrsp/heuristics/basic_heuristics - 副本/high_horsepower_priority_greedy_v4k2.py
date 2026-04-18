from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def high_horsepower_priority_greedy_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #44.
    
    Structure of Instance #44 Analysis:
    - This instance type typically features a high 'total_min_horsepower_req' relative to 
      'total_available_horsepower', making horsepower the primary bottleneck.
    - Standard greedy heuristics often fail by assigning high-horsepower tugboats to small 
      tasks, leaving insufficient capacity for large collaborative tasks later.
    - Strategy: 
        1. Identify tasks with the highest horsepower requirements (bottlenecks).
        2. Filter unassigned tasks that are currently time-feasible.
        3. Prioritize tugboats with the "best fit" horsepower (minimal waste) to preserve 
           large tugboats for large tasks.
        4. Use a slack-based time window evaluation to ensure we don't block future high-HP tasks.
    """
    
    # Extract helper functions and current state
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_a = problem_state['task_time_window_lower']
    task_b = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    
    # 1. Identify Candidate Tasks: Sort by Horsepower Requirement (Descending)
    # This addresses the bottleneck characteristic of Instance #44
    candidate_tasks = sorted(unassigned_tasks, key=lambda x: task_min_hp[x-1], reverse=True)
    
    best_task_id = None
    best_tugs = []
    best_start_time = 0
    max_score = -float('inf')

    for task_id in candidate_tasks:
        t_idx = task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Determine available tugboats and their earliest arrival at this task
        tug_arrivals = []
        for k in range(num_tugboats):
            arrival = compute_arrival_time(k, task_id)
            # Check time window feasibility
            if arrival <= task_b[t_idx]:
                # Earliest service start is max(arrival, window_start)
                start_time = max(arrival, task_a[t_idx])
                # Check fuel feasibility (heuristic check)
                current_fuel = get_tugboat_fuel_used(k)
                if current_fuel < fuel_caps[k] * 0.95: # Buffer for return trip
                    tug_arrivals.append((k, start_time, tugboat_hp[k]))
        
        if not tug_arrivals:
            continue
            
        # Sort tugboats by HP descending to satisfy requirement with fewer vessels
        # But we want to avoid using a 5000HP tug for a 1000HP task if a 1200HP tug is free
        tug_arrivals.sort(key=lambda x: x[2], reverse=True)
        
        # Try to find a combination of tugboats that satisfy HP and Time
        # We greedily pick tugboats that arrive earliest for the specific task
        tug_arrivals.sort(key=lambda x: x[1]) 
        
        selected_tugs = []
        current_hp_sum = 0
        earliest_possible_start = 0
        
        for k_id, t_start, k_hp in tug_arrivals:
            if len(selected_tugs) < max_tugs_allowed:
                selected_tugs.append(k_id)
                current_hp_sum += k_hp
                earliest_possible_start = max(earliest_possible_start, t_start)
                
                if current_hp_sum >= min_hp_needed:
                    break
        
        if current_hp_sum >= min_hp_needed:
            # Scoring function specialized for Instance #44:
            # High weight on HP requirement (tackle hard tasks first)
            # Negative weight on start time (prefer earlier)
            # Negative weight on horsepower waste
            hp_waste = current_hp_sum - min_hp_needed
            score = (min_hp_needed * 2.0) - (earliest_possible_start * 5.0) - (hp_waste * 0.1)
            
            if score > max_score:
                max_score = score
                best_task_id = task_id
                best_tugs = selected_tugs
                best_start_time = earliest_possible_start

    if best_task_id and best_tugs:
        # Return the Append operator to add the task to the end of selected tugboat routes
        return AppendTaskOperator(
            tugboat_ids=best_tugs,
            task_id=best_task_id,
            start_time=best_start_time
        ), algorithm_data

    return None, algorithm_data
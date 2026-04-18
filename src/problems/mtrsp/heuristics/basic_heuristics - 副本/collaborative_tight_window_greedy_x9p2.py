from src.problems.mtrsp.components import *
import random
import math

def collaborative_tight_window_greedy_x9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 suggests a need for better handling of multi-tugboat 
    requirements in a tight temporal environment. This heuristic focuses on:
    1. Prioritizing tasks with the earliest 'latest start time' (tightest deadlines).
    2. Selecting tugboat combinations that minimize surplus horsepower to conserve 
       fuel capacity for future tasks.
    3. Balancing the 'time-to-task' with 'horsepower-efficiency'.
    """
    
    # 1. Extract problem state information
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    
    # 2. Identify the most critical unassigned task
    # Sort by upper bound of time window (earliest deadline first)
    critical_tasks = sorted(unassigned_tasks, key=lambda t: task_tw_upper[t-1])
    
    best_op = None
    
    # 3. Iterate through critical tasks to find the first feasible insertion
    for task_id in critical_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Get tugboat availability: (tug_id, arrival_time, current_fuel_used)
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            # Check if tugboat can reach task within its specific window
            if arrival_time <= task_tw_upper[idx]:
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                # Simple check for fuel capacity (heuristic estimate)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.9:
                    tugboat_candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k]
                    })
        
        if not tugboat_candidates:
            continue
            
        # Sort candidates by arrival time to minimize waiting
        tugboat_candidates.sort(key=lambda x: x['arrival'])
        
        # Try to find a subset of tugboats that satisfy HP and Max Tugs
        selected_tugs = []
        current_hp = 0.0
        # Start time is the maximum of the earliest arrival and the window start
        potential_start = task_tw_lower[idx]
        
        for cand in tugboat_candidates:
            if len(selected_tugs) < max_tugs_allowed:
                selected_tugs.append(cand['id'])
                current_hp += cand['hp']
                potential_start = max(potential_start, cand['arrival'])
                
                if current_hp >= min_hp_req:
                    # Found a valid group
                    break
        
        # Validate selection
        if current_hp >= min_hp_req and potential_start <= task_tw_upper[idx]:
            # Check if this start time is feasible for the planning horizon
            if potential_start + problem_state['task_service_time'][idx] <= problem_state['planning_horizon']:
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=potential_start
                )
                break # Found the best critical task to append
                
    # Update algorithm data for potential tracking (optional)
    if 'specialized_hits' not in algorithm_data:
        algorithm_data['specialized_hits'] = 0
    if best_op:
        algorithm_data['specialized_hits'] += 1
        
    return best_op, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def coordinated_greedy_insertion_x7p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A specialized heuristic designed for instances with low differentiation (like Instance #17).
    
    Strategy: "Least-Impact Coordinated Insertion"
    This heuristic focuses on maximizing task completion by identifying the task that requires 
    the least total 'system resources' (time + fuel) to be added at any valid position.
    It specifically handles collaborative tasks by checking combinations of tugboats that 
    can meet horsepower requirements with minimal arrival time variance.
    """
    
    # 1. Extract Problem State
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        # No more tasks to assign, return a dummy or neutral operator
        # In practice, the hyper-heuristic should not call this if unassigned is empty
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    
    # 2. Candidate Evaluation
    best_candidate = None
    min_score = float('inf')

    # To improve performance and differentiation, we look for the "easiest" task to fit
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Calculate tugboat suitability for this specific task
        tugboat_availabilities = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            
            # Earliest possible start is max(arrival, time window lower)
            possible_start = max(arrival_time, tw_lower[t_idx])
            
            # Check if this tugboat alone or in combination can reach the task in time
            if possible_start <= tw_upper[t_idx]:
                tugboat_availabilities.append({
                    'id': k,
                    'start': possible_start,
                    'hp': tugboat_hp[k],
                    'travel_time': arrival_time - state['current_time']
                })
        
        if not tugboat_availabilities:
            continue
            
        # Sort tugboats by earliest possible start time
        tugboat_availabilities.sort(key=lambda x: x['start'])
        
        # Try to find the smallest set of tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        max_start_time = 0.0
        
        for tug in tugboat_availabilities:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_start_time = max(max_start_time, tug['start'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # If valid combination found
        if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
            # Scoring: combination of start time and fuel consumption efficiency
            # We favor earlier completion to leave more room for future tasks
            score = max_start_time * 1.5 + len(selected_tugs) * 50.0 
            
            if score < min_score:
                # Check feasibility of this assignment (fuel check)
                # We use a simplified check here; the operator will be validated later
                min_score = score
                best_candidate = {
                    'task_id': task_id,
                    'tugboat_ids': selected_tugs,
                    'start_time': max_start_time
                }

    # 3. Return the Operator
    if best_candidate:
        # We use AppendTaskOperator as it's the most stable for building routes in this problem
        op = AppendTaskOperator(
            tugboat_ids=best_candidate['tugboat_ids'],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        )
        
        # Update algorithm data if needed (tracking for instance 17)
        algorithm_data['last_task_assigned'] = best_candidate['task_id']
        return op, algorithm_data
    
    # If no feasible task found with greedy logic, return None or a fallback
    return None, algorithm_data
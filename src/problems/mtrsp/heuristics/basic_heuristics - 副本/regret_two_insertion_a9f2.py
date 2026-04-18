import math
from typing import Tuple, List, Dict, Union
from src.problems.mtrsp.components import Solution, InsertTaskOperator, AppendTaskOperator

def regret_two_insertion_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator, None], dict]:
    """
    Implements a Regret-2 Insertion heuristic.
    Identifies the task that would be most difficult to schedule if its best 
    option were lost, by calculating the difference between the best and 
    second-best insertion costs across all tugboats.
    """
    
    # 1. Extract state and helper functions
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    # Instance parameters
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']

    regret_scores = []

    # 2. Evaluate each unassigned task for Regret-2
    for task_id in unassigned_tasks:
        idx = task_id - 1
        feasible_options = [] # List of (cost, tug_id, start_time)
        
        # We simplify by looking for single-tugboat assignments that satisfy HP
        for k in range(num_tugboats):
            if tug_hp[k] < task_min_hp[idx]:
                continue
            
            # Check feasibility (Time and Fuel)
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            start_time = max(arrival_time, tw_lower[idx])
            
            # Constraint: Time Window
            if start_time > tw_upper[idx]:
                continue
            
            # Constraint: Planning Horizon
            if start_time + service_durations[idx] > problem_state['planning_horizon']:
                continue
            
            # Calculate Marginal Transit Fuel Cost (Approximation: current pos -> task)
            state = get_tugboat_state(k, current_sol)
            curr_loc = state['current_location']
            key = f"{curr_loc}_{task_id}"
            
            if key in time_matrix:
                travel_time = time_matrix[key]
                cost = tug_beta[k] * tug_hp[k] * travel_time
                feasible_options.append((cost, k, start_time))
        
        # Calculate Regret
        if not feasible_options:
            continue
            
        feasible_options.sort(key=lambda x: x[0])
        
        best_cost = feasible_options[0][0]
        # If only one option exists, regret is defined against a large penalty or the second best is 'infinite'
        second_best_cost = feasible_options[1][0] if len(feasible_options) > 1 else best_cost + 5000.0
        
        regret_value = second_best_cost - best_cost
        regret_scores.append({
            'regret': regret_value,
            'task_id': task_id,
            'tug_id': feasible_options[0][1],
            'start_time': feasible_options[0][2]
        })

    # 3. Select task with maximum regret
    if not regret_scores:
        return None, algorithm_data
    
    # Sort by regret descending
    regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = regret_scores[0]
    
    # Return Append Operator (appending to the end of the selected tugboat's route)
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['tug_id'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start_time']
    )
    
    return operator, algorithm_data
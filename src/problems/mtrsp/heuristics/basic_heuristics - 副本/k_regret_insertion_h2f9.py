from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple
import math

def k_regret_insertion_h2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Implements a 2-regret heuristic for the MTRSP.
    Prioritizes tasks that have the largest difference between their best and second-best 
    insertion costs to avoid 'regret' later in the scheduling process.
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    tug_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    time_matrix = problem_state['time_matrix']
    task_durations = problem_state['task_service_time']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']

    regret_list = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # We look for the best single-tugboat or collaborative pairs/triplets
        # To keep it efficient and diverse, we evaluate insertion at the end of routes
        feasible_options = []
        
        # 1. Evaluate single tugboat feasibility
        for k in range(num_tugs):
            if tug_hp[k] < min_hp_needed:
                continue
                
            state = problem_state['get_tugboat_state'](k, current_sol)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Distance from current location to task entrance
            travel_key = f"{curr_loc}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = curr_time + time_matrix[travel_key]
            start_time = max(arrival_time, tw_lower[idx])
            
            # Check time window and planning horizon
            if start_time <= tw_upper[idx] and (start_time + task_durations[idx] <= problem_state['planning_horizon']):
                # Calculate marginal fuel cost
                transit_fuel = beta[k] * tug_hp[k] * time_matrix[travel_key]
                service_fuel = alpha[k] * tug_hp[k] * task_durations[idx]
                cost = transit_fuel + service_fuel
                feasible_options.append({'tugs': [k], 'start': start_time, 'cost': cost})

        # 2. Evaluate collaborative pairs (for diversity if single tug isn't enough or efficient)
        if max_tugs_allowed >= 2:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if tug_hp[k1] + tug_hp[k2] < min_hp_needed:
                        continue
                    
                    s1 = problem_state['get_tugboat_state'](k1, current_sol)
                    s2 = problem_state['get_tugboat_state'](k2, current_sol)
                    
                    t1_arr = s1['current_time'] + time_matrix.get(f"{s1['current_location']}_{task_id}", 999)
                    t2_arr = s2['current_time'] + time_matrix.get(f"{s2['current_location']}_{task_id}", 999)
                    
                    combined_start = max(t1_arr, t2_arr, tw_lower[idx])
                    
                    if combined_start <= tw_upper[idx] and (combined_start + task_durations[idx] <= problem_state['planning_horizon']):
                        c1 = (beta[k1] * tug_hp[k1] * time_matrix.get(f"{s1['current_location']}_{task_id}", 0)) + (alpha[k1] * tug_hp[k1] * task_durations[idx])
                        c2 = (beta[k2] * tug_hp[k2] * time_matrix.get(f"{s2['current_location']}_{task_id}", 0)) + (alpha[k2] * tug_hp[k2] * task_durations[idx])
                        feasible_options.append({'tugs': [k1, k2], 'start': combined_start, 'cost': c1 + c2})

        if not feasible_options:
            continue
            
        # Sort options by cost
        feasible_options.sort(key=lambda x: x['cost'])
        
        best_cost = feasible_options[0]['cost']
        second_best_cost = feasible_options[1]['cost'] if len(feasible_options) > 1 else best_cost + problem_state['penalty_weight']
        
        regret_value = second_best_cost - best_cost
        regret_list.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_option': feasible_options[0]
        })

    if not regret_list:
        return None, algorithm_data

    # Selection: Task with the MAX regret
    regret_list.sort(key=lambda x: x['regret'], reverse=True)
    winner = regret_list[0]
    
    # Execute insertion via AppendTaskOperator (since we evaluated end-of-route)
    operator = AppendTaskOperator(
        tugboat_ids=winner['best_option']['tugs'],
        task_id=winner['task_id'],
        start_time=winner['best_option']['start']
    )
    
    return operator, algorithm_data
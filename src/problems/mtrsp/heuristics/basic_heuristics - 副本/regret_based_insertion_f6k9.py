import math
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, AppendTaskOperator

def regret_based_insertion_f6k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Implements a 2-Regret Insertion Heuristic.
    Selects the task with the largest difference between its best and second-best 
    insertion cost (regret) to avoid being forced into high-cost assignments later.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    task_duration = problem_state['task_service_time']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    fuel_cap = problem_state['tugboat_fuel_capacity']

    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_allowed = task_max_tugs[idx]
        
        # Evaluate all tugboats for this task
        tugboat_options = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Calculate arrival
            key = f"{curr_loc}_{task_id}"
            travel_t = time_matrix.get(key, 1e6)
            arrival_t = curr_time + travel_t
            
            # Feasibility check: Time Window
            start_t = max(arrival_t, tw_lower[idx])
            if start_t > tw_upper[idx]:
                continue
                
            # Feasibility check: Fuel
            travel_fuel = beta[k] * tugboat_hp[k] * travel_t
            service_fuel = alpha[k] * tugboat_hp[k] * task_duration[idx]
            current_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Estimate return to depot for fuel check
            key_return = f"{task_id}_{num_tasks + 1}" if 'num_tasks' in problem_state else f"{task_id}_{len(task_min_hp)+1}"
            return_t = time_matrix.get(key_return, 0)
            return_fuel = beta[k] * tugboat_hp[k] * return_t
            
            if current_fuel + travel_fuel + service_fuel + return_fuel > fuel_cap[k]:
                continue
            
            cost = travel_fuel + service_fuel
            tugboat_options.append({'id': k, 'cost': cost, 'start': start_t})

        if not tugboat_options:
            continue

        # Sort tugboats by cost for this specific task
        tugboat_options.sort(key=lambda x: x['cost'])
        
        # Form potential collaborative groups
        # For this heuristic, we greedily pick the best k tugboats that satisfy HP
        valid_groups = []
        for i in range(len(tugboat_options)):
            group = []
            current_group_hp = 0
            group_cost = 0
            max_start = 0
            
            for j in range(i, len(tugboat_options)):
                if len(group) >= max_allowed: break
                group.append(tugboat_options[j]['id'])
                current_group_hp += tugboat_hp[tugboat_options[j]['id']]
                group_cost += tugboat_options[j]['cost']
                max_start = max(max_start, tugboat_options[j]['start'])
                
                if current_group_hp >= required_hp:
                    valid_groups.append({'tugs': group, 'cost': group_cost, 'start': max_start})
                    break
        
        if not valid_groups:
            continue
            
        valid_groups.sort(key=lambda x: x['cost'])
        
        best_cost = valid_groups[0]['cost']
        second_best_cost = valid_groups[1]['cost'] if len(valid_groups) > 1 else best_cost + 5000 # High regret if only one option
        
        regret = second_best_cost - best_cost
        task_regrets.append({
            'task_id': task_id,
            'regret': regret,
            'tugs': valid_groups[0]['tugs'],
            'start': valid_groups[0]['start']
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with MAX regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_selection = task_regrets[0]

    operator = AppendTaskOperator(
        tugboat_ids=best_selection['tugs'],
        task_id=best_selection['task_id'],
        start_time=best_selection['start']
    )

    return operator, algorithm_data
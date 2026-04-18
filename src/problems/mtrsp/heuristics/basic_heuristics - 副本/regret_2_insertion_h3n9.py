from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def regret_2_insertion_h3n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Implements a Regret-2 Insertion strategy. 
    Selects the task with the largest difference between its best and second-best 
    insertion costs to minimize future assignment conflicts.
    """
    
    # 1. Extract Helper Functions and State
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_solution)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_alpha = problem_state['tugboat_alpha']
    tg_beta = problem_state['tugboat_beta']
    
    regret_list = []

    # 2. Evaluate Regret for each unassigned task
    for task_id in unassigned_tasks:
        idx = task_id - 1
        max_req = task_max_tugs[idx]
        min_hp_req = task_min_hp[idx]
        
        insertion_options = [] # List of (cost, tugboat_ids, positions, start_time)
        
        # We check potential tugboat combinations (simplified to single or pairs for efficiency)
        # Try single tugboats first
        for k in range(num_tugboats):
            if tg_hp[k] < min_hp_req and max_req == 1:
                continue
            
            # Find best position in route k
            route = current_solution.routes[k]
            for pos in range(len(route) + 1):
                # Calculate feasible start time
                # Predecessor time
                if pos == 0:
                    prev_loc = 0
                    prev_finish = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_loc = prev_task
                    prev_finish = current_solution.task_start_times[prev_task] + serv_time[prev_task-1]
                
                travel_key = f"{prev_loc}_{task_id}"
                arrival_time = prev_finish + time_matrix.get(travel_key, 0.0)
                actual_start = max(arrival_time, tw_lower[idx])
                
                if actual_start > tw_upper[idx]:
                    continue # Infeasible
                
                # Check successor (if any)
                feasible = True
                if pos < len(route):
                    next_task = route[pos]
                    travel_back_key = f"{task_id}_{next_task}"
                    next_arrival = actual_start + serv_time[idx] + time_matrix.get(travel_back_key, 0.0)
                    if next_arrival > current_solution.task_start_times[next_task]:
                        feasible = False
                
                if feasible and tg_hp[k] >= min_hp_req:
                    # Calculate incremental fuel cost
                    # Note: Simplified cost as change in transit fuel
                    cost = tg_beta[k] * tg_hp[k] * time_matrix.get(travel_key, 0.0)
                    insertion_options.append((cost, [k], [pos], actual_start))

        # Sort options by cost
        insertion_options.sort(key=lambda x: x[0])
        
        if not insertion_options:
            continue
            
        best_cost = insertion_options[0][0]
        second_best_cost = insertion_options[1][0] if len(insertion_options) > 1 else best_cost + 5000.0
        
        regret_value = second_best_cost - best_cost
        regret_list.append({
            'regret': regret_value,
            'task_id': task_id,
            'tugboat_ids': insertion_options[0][1],
            'positions': insertion_options[0][2],
            'start_time': insertion_options[0][3]
        })

    if not regret_list:
        return None, algorithm_data

    # 3. Choose task with MAX regret
    best_candidate = max(regret_list, key=lambda x: x['regret'])
    
    # 4. Return the Operator
    operator = InsertTaskOperator(
        tugboat_ids=best_candidate['tugboat_ids'],
        task_id=best_candidate['task_id'],
        positions=best_candidate['positions'],
        start_time=best_candidate['start_time']
    )
    
    return operator, algorithm_data
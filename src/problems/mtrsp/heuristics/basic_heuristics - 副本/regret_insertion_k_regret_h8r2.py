from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Tuple, Union

def regret_insertion_k_regret_h8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    Regret-based insertion heuristic (k-regret).
    Identifies tasks that would be most difficult to schedule if not selected immediately
    by calculating the difference between the best and second-best insertion costs.
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    tug_hp = problem_state['tugboat_horsepower']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        # Task parameters (0-indexed in lists)
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs_req = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        dur = problem_state['task_service_time'][idx]
        
        insertion_options = []

        # Evaluate all tugboats for potential insertion
        for k in range(num_tugs):
            tug_state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            
            # Earliest possible start is max of arrival and time window opening
            earliest_start = max(arrival_time, a_s)
            
            if earliest_start <= b_s:
                # Calculate incremental fuel cost for this tugboat
                # Cost = Beta * HP * travel_time + Alpha * HP * service_duration
                # Note: We simplify by looking at the cost to reach this task
                curr_loc = tug_state['current_location']
                travel_key = f"{curr_loc}_{task_id}"
                travel_time = problem_state['time_matrix'].get(travel_key, 0.0)
                
                cost = (problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time) + \
                       (problem_state['tugboat_alpha'][k] * tug_hp[k] * dur)
                
                insertion_options.append({
                    'tug_id': k,
                    'start_time': earliest_start,
                    'cost': cost,
                    'hp': tug_hp[k]
                })

        # Sort options by cost
        insertion_options.sort(key=lambda x: x['cost'])
        
        # Find feasible sets (Single or Collaborative)
        feasible_sets = []
        # Attempt to find the best combination of tugboats for this task
        # We use a simplified greedy selection of tugboats for the collaborative check
        current_hp = 0
        selected_tugs = []
        best_start_time = 0
        total_set_cost = 0
        
        for opt in insertion_options:
            if len(selected_tugs) < max_tugs_req:
                selected_tugs.append(opt['tug_id'])
                current_hp += opt['hp']
                best_start_time = max(best_start_time, opt['start_time'])
                total_set_cost += opt['cost']
                
                if current_hp >= min_hp:
                    feasible_sets.append({
                        'tug_ids': list(selected_tugs),
                        'cost': total_set_cost,
                        'start_time': best_start_time
                    })
                    # We only care about the best and second best sets for regret
                    if len(feasible_sets) >= 2:
                        break
        
        if len(feasible_sets) >= 1:
            best_cost = feasible_sets[0]['cost']
            # Regret is the cost difference to the next best option
            # If no second option exists, we assign a high regret to prioritize it
            regret_val = (feasible_sets[1]['cost'] - best_cost) if len(feasible_sets) > 1 else 5000.0
            
            task_regrets.append({
                'task_id': task_id,
                'tug_ids': feasible_sets[0]['tug_ids'],
                'start_time': feasible_sets[0]['start_time'],
                'regret': regret_val
            })

    if not task_regrets:
        return None, algorithm_data

    # Pick the task with the MAXIMUM regret (highest loss if not picked)
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_regrets[0]

    # Use AppendTaskOperator to add to the end of selected tugboat routes
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['tug_ids'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start_time']
    )

    return operator, algorithm_data
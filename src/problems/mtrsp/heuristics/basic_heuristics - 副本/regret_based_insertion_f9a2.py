from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Tuple, Union

def regret_based_insertion_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    A Regret-based Insertion heuristic for MTRSP.
    Strategy: For each unassigned task, calculate the cost of the best and second-best 
    insertion options. The 'regret' is the difference between these costs.
    The task with the highest regret is selected for insertion.
    """
    
    # 1. Extract necessary data from problem state
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data
    
    num_tugboats = problem_state['num_tugboats']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # Pre-calculate tugboat states
    tug_states = [problem_state['get_tugboat_state'](k) for k in range(num_tugboats)]
    
    task_regrets = []
    
    # 2. Evaluate insertion options for each unassigned task
    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Find feasible tugboats and their individual costs for this task
        # Cost here is defined as (travel time to task) * HP * beta
        feasible_options = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Key for time matrix: '0_j' if at depot, else 'i_j'
            key = f"{curr_loc}_{task_id}" if curr_loc != 0 else f"0_{task_id}"
            travel_time = time_matrix.get(key, 9999)
            arrival_time = curr_time + travel_time
            
            # Check time window feasibility
            if arrival_time <= task_tw_upper[idx]:
                start_time = max(arrival_time, task_tw_lower[idx])
                # Check fuel (simplified check for the single leg)
                cost = travel_time * tugboat_hp[k] * problem_state['tugboat_beta'][k]
                feasible_options.append({
                    'tugboat_id': k,
                    'cost': cost,
                    'start_time': start_time,
                    'hp': tugboat_hp[k]
                })
        
        # Sort options by cost
        feasible_options.sort(key=lambda x: x['cost'])
        
        # MTRSP specific: Task might need multiple tugboats
        # We find the best set of tugboats to satisfy HP
        def get_best_combination(options):
            if not options: return None
            selected = []
            total_hp = 0
            total_cost = 0
            latest_start = 0
            for opt in options:
                selected.append(opt['tugboat_id'])
                total_hp += opt['hp']
                total_cost += opt['cost']
                latest_start = max(latest_start, opt['start_time'])
                if total_hp >= min_hp_req and len(selected) <= max_tugs_allowed:
                    return {'tugs': selected, 'cost': total_cost, 'start': latest_start}
                if len(selected) >= max_tugs_allowed:
                    break
            return None

        best_combo = get_best_combination(feasible_options)
        
        if best_combo:
            # Calculate regret using the "next best" tugboat variation
            # If we exclude the cheapest tugboat from the first combo, what's the next best cost?
            second_best_combo = get_best_combination(feasible_options[1:])
            
            regret_val = (second_best_combo['cost'] - best_combo['cost']) if second_best_combo else 5000
            
            task_regrets.append({
                'task_id': task_id,
                'regret': regret_val,
                'operator_data': best_combo
            })
            
    if not task_regrets:
        return None, algorithm_data

    # 3. Select task with maximum regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_task = task_regrets[0]
    
    # 4. Create Operator
    # Since we are building routes by appending to current ends:
    op = AppendTaskOperator(
        tugboat_ids=best_task['operator_data']['tugs'],
        task_id=best_task['task_id'],
        start_time=best_task['operator_data']['start']
    )
    
    return op, algorithm_data
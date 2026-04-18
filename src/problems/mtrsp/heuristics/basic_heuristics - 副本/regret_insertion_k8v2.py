from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def regret_insertion_k8v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    Implements a Regret-based Insertion heuristic.
    Identifies tasks that would suffer the most if not inserted in their best current position.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_service_time = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    
    # Pre-calculate tugboat states
    tug_states = [problem_state['get_tugboat_state'](k) for k in range(num_tugboats)]
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        feasible_insertions = []
        
        # Evaluate appending to each tugboat (simplified insertion for this VRP variant)
        for k in range(num_tugboats):
            # Check Horsepower and Capacity (simplified check for speed)
            if tug_hp[k] < task_min_hp[idx] and task_max_tugs[idx] == 1:
                continue
                
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            start_time = max(arrival_time, problem_state['task_time_window_lower'][idx])
            
            # Feasibility Check: Time Window
            if start_time > problem_state['task_time_window_upper'][idx]:
                continue
            
            # Feasibility Check: Planning Horizon
            if start_time + task_service_time[idx] > problem_state['planning_horizon']:
                continue
            
            # Cost Calculation (Incremental Fuel)
            # Transit fuel: beta * HP * travel_time
            curr_loc = tug_states[k]['current_location']
            travel_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            
            transit_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time
            service_fuel = problem_state['tugboat_alpha'][k] * tug_hp[k] * task_service_time[idx]
            incremental_cost = transit_fuel + service_fuel
            
            feasible_insertions.append({
                'tugboat_id': k,
                'start_time': start_time,
                'cost': incremental_cost
            })
            
        if not feasible_insertions:
            continue
            
        # Sort insertions by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Calculate Regret (Difference between 2nd best and 1st best)
        if len(feasible_insertions) > 1:
            regret_value = feasible_insertions[1]['cost'] - feasible_insertions[0]['cost']
        else:
            # High regret for tasks with only one option
            regret_value = problem_state['penalty_weight'] * 0.5 
            
        task_regrets.append({
            'task_id': task_id,
            'best_insertion': feasible_insertions[0],
            'regret': regret_value
        })

    if not task_regrets:
        return None, algorithm_data

    # Selection: Task with the highest regret
    # This task is the most "urgent" in terms of cost-efficiency loss
    target = max(task_regrets, key=lambda x: x['regret'])
    
    best_ins = target['best_insertion']
    
    # Create the operator (Append is used here as it's the safest building block for the routes)
    operator = AppendTaskOperator(
        tugboat_ids=best_ins['tugboat_id'],
        task_id=target['task_id'],
        start_time=best_ins['start_time']
    )
    
    # Update algorithm data for possible multi-stage memory
    algorithm_data['last_task_regret'] = target['regret']
    
    return operator, algorithm_data
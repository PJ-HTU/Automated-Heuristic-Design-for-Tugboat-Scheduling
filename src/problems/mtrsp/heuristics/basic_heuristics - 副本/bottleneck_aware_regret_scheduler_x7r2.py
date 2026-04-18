from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def bottleneck_aware_regret_scheduler_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Strategic Heuristic: Bottleneck-Aware Regret Scheduler.
    
    Features:
    1. Regret-based Priority: Calculates the cost difference between the best and second-best 
       tugboat group assignments to identify tasks that will become 'impossible' if not handled now.
    2. Versatility Preservation: Prefers using tugboats with lower 'versatility' (HP/Fuel ratio) 
       for simple tasks, keeping high-performance tugboats available.
    3. Look-ahead Feasibility: Ensures the full circuit (depot -> tasks -> depot) is valid.
    """
    
    # Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data

    task_assignment_options = []

    # 1. Evaluate all unassigned tasks for potential 'regret'
    for t_id in unassigned:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        duration = task_service_time[t_idx]
        
        valid_tugs_for_task = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            key_to_task = f"{curr_loc}_{t_id}"
            if key_to_task not in time_matrix: continue
            
            t_to_task = time_matrix[key_to_task]
            arrival_time = state['current_time'] + t_to_task
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Return path check
            key_to_depot = f"{t_id}_{num_tasks + 1}"
            t_to_depot = time_matrix.get(key_to_depot, 0)
            
            # Feasibility: Time and Fuel
            if start_time > task_tw_upper[t_idx] or (start_time + duration + t_to_depot) > planning_horizon:
                continue
                
            fuel_needed = (t_to_task * tug_beta[k] * tug_hp[k] + 
                           duration * tug_alpha[k] * tug_hp[k] + 
                           t_to_depot * tug_beta[k] * tug_hp[k])
            
            if curr_fuel + fuel_needed > tug_fuel_cap[k]:
                continue
            
            # Versatility score: Higher means tugboat is more 'valuable' for other tasks
            # We want to use tugboats with lower scores first
            versatility = (tug_hp[k] / max(tug_alpha[k], 0.001)) * (tug_fuel_cap[k] / 1000.0)
            
            valid_tugs_for_task.append({
                'id': k,
                'hp': tug_hp[k],
                'arrival': arrival_time,
                'start': start_time,
                'cost': fuel_needed,
                'versatility': versatility
            })
            
        if not valid_tugs_for_task:
            continue
            
        # 2. Find the best possible group for this task
        # Strategy: Sort primarily by start time to minimize delay, then by cost
        valid_tugs_for_task.sort(key=lambda x: (x['start'], x['versatility']))
        
        # We look for the best group (lowest combined cost/start_time)
        # To calculate regret, we need at least two distinct group possibilities
        # For simplicity in heuristic, we use the sum of costs of top-N tugboats
        best_group = []
        running_hp = 0
        for tug in valid_tugs_for_task:
            best_group.append(tug)
            running_hp += tug['hp']
            if running_hp >= req_hp: break
            
        if running_hp >= req_hp and len(best_group) <= max_tugs:
            group_start = max(t['start'] for t in best_group)
            group_cost = sum(t['cost'] for t in best_group)
            
            # Regret calculation: How much worse is the next best individual tugboat?
            # If only one group is possible, regret is high (bottleneck)
            regret = 10000.0 if len(valid_tugs_for_task) <= len(best_group) else \
                     (valid_tugs_for_task[len(best_group)]['start'] - best_group[0]['start']) * 500 + \
                     (valid_tugs_for_task[len(best_group)]['cost'] - best_group[0]['cost'])
            
            task_assignment_options.append({
                'task_id': t_id,
                'group': [t['id'] for t in best_group],
                'start_time': group_start,
                'regret': regret,
                'urgency': task_tw_upper[t_idx] - group_start
            })

    if not task_assignment_options:
        return None, algorithm_data

    # 3. Decision: Pick task with highest Regret, then lowest Urgency (Slack)
    task_assignment_options.sort(key=lambda x: (-x['regret'], x['urgency']))
    
    best_option = task_assignment_options[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_option['group'],
        task_id=best_option['task_id'],
        start_time=best_option['start_time']
    ), algorithm_data
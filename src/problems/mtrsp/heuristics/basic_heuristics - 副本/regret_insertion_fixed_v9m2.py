from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def regret_insertion_fixed_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator, None], dict]:
    """
    Improved Regret-based Insertion heuristic with strict feasibility checks.
    Ensures fuel capacity, planning horizon (including return trip), and 
    time windows are strictly respected.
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
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    num_tasks = problem_state['num_tasks']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        feasible_insertions = []
        
        # We prioritize single-tugboat feasibility first. 
        # Multi-tugboat tasks are handled by filling HP requirements iteratively.
        for k in range(num_tugboats):
            # 1. Basic HP capability check for single-tugboat assignments
            # If the task requires more HP than this tugboat has, and only 1 tug is allowed, it's impossible.
            if tug_hp[k] < task_min_hp[t_idx] and task_max_tugs[t_idx] <= 1:
                continue
            
            # 2. Get Current Tugboat State
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # 3. Calculate Timing
            travel_key = f"{curr_loc}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = curr_time + time_matrix[travel_key]
            start_time = max(arrival_time, problem_state['task_time_window_lower'][t_idx])
            finish_time = start_time + task_service_time[t_idx]
            
            # Check Time Window and Planning Horizon
            if start_time > problem_state['task_time_window_upper'][t_idx]:
                continue
            
            # 4. Return to Depot Check (Crucial for Feasibility)
            # The tugboat must be able to return to the depot (node n+1) before planning_horizon
            return_key = f"{task_id}_{num_tasks + 1}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            if finish_time + return_travel_time > planning_horizon:
                continue
                
            # 5. Fuel Consumption Check
            # Service fuel
            s_fuel = alpha[k] * tug_hp[k] * task_service_time[t_idx]
            # Transit fuel to task
            t_fuel = beta[k] * tug_hp[k] * time_matrix[travel_key]
            # Return fuel (must account for the change in return trip from previous last task to new last task)
            # To be safe and efficient, we check if: Total used + new_transit + service + new_return <= Capacity
            # Note: get_tugboat_fuel_used already includes a return trip from the CURRENT last task.
            # We subtract the old return trip and add the new transit + service + new return.
            
            old_return_time = 0.0
            if curr_loc != 0:
                old_return_key = f"{curr_loc}_{num_tasks + 1}"
                old_return_time = time_matrix.get(old_return_key, 0.0)
            
            old_return_fuel = beta[k] * tug_hp[k] * old_return_time
            new_return_fuel = beta[k] * tug_hp[k] * return_travel_time
            
            projected_fuel = curr_fuel - old_return_fuel + t_fuel + s_fuel + new_return_fuel
            
            if projected_fuel > fuel_cap[k]:
                continue
            
            # If all checks pass, it's a feasible insertion
            incremental_cost = t_fuel + s_fuel + (new_return_fuel - old_return_fuel)
            feasible_insertions.append({
                'tugboat_id': k,
                'start_time': start_time,
                'cost': incremental_cost
            })
            
        if not feasible_insertions:
            continue
            
        # Sort by cost (incremental fuel)
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Calculate Regret
        if len(feasible_insertions) > 1:
            regret_value = feasible_insertions[1]['cost'] - feasible_insertions[0]['cost']
        else:
            # High regret for tasks with only one feasible tugboat
            regret_value = problem_state['penalty_weight'] * 0.1
            
        task_regrets.append({
            'task_id': task_id,
            'best_insertion': feasible_insertions[0],
            'regret': regret_value
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with highest regret (most constrained)
    target = max(task_regrets, key=lambda x: x['regret'])
    best_ins = target['best_insertion']
    
    # Check if task already has some tugboats assigned (collaborative task logic)
    # The AppendTaskOperator handles merging automatically.
    operator = AppendTaskOperator(
        tugboat_ids=best_ins['tugboat_id'],
        task_id=target['task_id'],
        start_time=best_ins['start_time']
    )
    
    return operator, algorithm_data
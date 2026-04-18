from src.problems.mtrsp.components import *
import numpy as np

def regret_based_insertion_r8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Regret-Based Insertion Heuristic (Regret-2).
    
    Instead of picking the task that is cheapest to insert (Greedy), this heuristic
    picks the task that will be most expensive if NOT inserted in its best position.
    It calculates the 'regret' as the difference between the 2nd best insertion cost 
    and the 1st best insertion cost across all tugboats.
    """
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        feasible_insertions = []
        
        # We evaluate inserting the task into every possible tugboat route
        # For simplicity in this regret-2, we look at single-tugboat feasibility first, 
        # as collaborative regret is exponentially more complex.
        for k in range(num_tugboats):
            # Horsepower check for single tugboat
            if tugboat_hp[k] < task_min_hp[idx]:
                continue
                
            tug_state = problem_state['get_tugboat_state'](k)
            curr_loc = tug_state['current_location']
            curr_time = tug_state['current_time']
            
            # Distance from current location to task entrance
            key = f"{curr_loc}_{task_id}"
            if key not in time_matrix: continue
            
            travel_time = time_matrix[key]
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, tw_lower[idx])
            
            # Time window & Horizon check
            if start_time <= tw_upper[idx] and (start_time + service_time[idx]) <= problem_state['planning_horizon']:
                # Calculate incremental fuel cost
                # 1. Travel fuel to task
                fuel_cost = problem_state['tugboat_beta'][k] * tugboat_hp[k] * travel_time
                # 2. Service fuel
                fuel_cost += problem_state['tugboat_alpha'][k] * tugboat_hp[k] * service_time[idx]
                
                feasible_insertions.append({
                    'tugboat_id': k,
                    'start_time': start_time,
                    'cost': fuel_cost,
                    'pos': tug_state['num_tasks_assigned']
                })
        
        if not feasible_insertions:
            continue
            
        # Sort insertions by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        if len(feasible_insertions) >= 2:
            regret_value = feasible_insertions[1]['cost'] - feasible_insertions[0]['cost']
        else:
            # If only one feasible spot, use a high penalty to prioritize it
            regret_value = 1e6 
            
        task_regrets.append({
            'task_id': task_id,
            'best': feasible_insertions[0],
            'regret': regret_value
        })

    if not task_regrets:
        return None, algorithm_data

    # Selection: Task with the HIGHEST regret (most to lose)
    target_item = max(task_regrets, key=lambda x: x['regret'])
    best_insertion = target_item['best']

    operator = InsertTaskOperator(
        tugboat_ids=best_insertion['tugboat_id'],
        task_id=target_item['task_id'],
        positions=best_insertion['pos'],
        start_time=best_insertion['start_time']
    )

    return operator, algorithm_data
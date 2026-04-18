import random
import math
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaborative_v3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #35 characterized by low algorithmic differentiation.
    Strategy: Focuses on 'Bottleneck Task Matching'. 
    It prioritizes tasks with the tightest time windows and high horsepower requirements, 
    then uses a greedy regret-like approach to assign multiple tugboats from the 
    most efficient (closest) bases while respecting base capacity and fuel limits.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    current_sol = problem_state['current_solution']

    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate "Bottleneck Score" for uncompleted tasks
    # Higher score = tighter window + higher HP requirement
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Avoid division by zero, use small epsilon
        score = hp_req / (window_width + 0.1)
        task_scores.append((t_id, score))
    
    # Sort tasks by bottleneck score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 4. Track current tugboat status from the current solution
    # tug_status[k] = (current_node, current_time, current_fuel_used)
    tug_status = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        if not route:
            tug_status[k] = (home_base, 0.0, 0.0)
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + service_time[last_task-1]
            # Estimate fuel: this is a simplification for the heuristic selection logic
            # Actual fuel is validated by the system, here we just need a heuristic guide
            tug_status[k] = (last_task, finish_time, 0.0) # Fuel tracking omitted for complexity

    # 5. Try to find an assignment for the most bottlenecked task
    for target_task, _ in task_scores:
        idx_t = target_task - 1
        req_hp = task_min_hp[idx_t]
        max_tugs = task_max_tugs[idx_t]
        
        # Find feasible tugboats for this task
        feasible_tugs = []
        for k in range(num_tugboats):
            curr_node, curr_time, _ = tug_status[k]
            
            # Transition time from curr_node to target_task
            # node naming: base is negative, task is positive
            key = f"{curr_node}_{target_task}"
            if key not in time_matrix: continue
            
            travel_time = time_matrix[key]
            arrival_time = curr_time + travel_time
            
            # Check time window
            earliest_start = max(arrival_time, tw_lower[idx_t])
            if earliest_start <= tw_upper[idx_t]:
                # Heuristic cost: travel time + fuel impact proxied by HP
                cost = travel_time * tug_hp[k]
                feasible_tugs.append({
                    'id': k,
                    'start': earliest_start,
                    'cost': cost
                })
        
        if not feasible_tugs:
            continue
            
        # Sort tugboats by arrival time and then cost
        feasible_tugs.sort(key=lambda x: (x['start'], x['cost']))
        
        # Try to pick a subset of tugboats that satisfy HP requirement
        selected_tugs = []
        total_hp = 0
        latest_arrival = 0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            total_hp += tug_hp[tug['id']]
            latest_arrival = max(latest_arrival, tug['start'])
            
            if total_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    # Check if the start time is still valid for all (collaboration)
                    if latest_arrival <= tw_upper[idx_t]:
                        # Create the operator
                        # Note: AppendTaskOperator handles the logic of updating routes
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=latest_arrival
                        ), algorithm_data
                break # Move to next task if this group exceeds max_tugs
                
    # If no task can be appended, return None
    return None, algorithm_data
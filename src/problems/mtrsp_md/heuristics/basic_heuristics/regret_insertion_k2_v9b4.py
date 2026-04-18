import math

def regret_insertion_k2_v9b4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion strategy.
    Calculates the regret value (difference between best and second-best insertion costs)
    for each unassigned task and inserts the task with the highest regret.
    """
    # 1. Extract environment data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    task_regrets = []

    for task_id in unassigned_tasks:
        possible_insertions = []
        
        # We look for the best single tugboat or minimum group for the task
        # To simplify the logic for a single operator step, we evaluate single-tugboat feasibility
        for k in range(num_tugboats):
            # Check if tugboat alone can handle horsepower (simplified for regret calculation)
            if tug_hp[k] < task_min_hp[task_id - 1]:
                continue
                
            route = current_sol.routes[k]
            base_idx = tug_base_map[k]
            origin_node = str(base_idx)
            dest_node = str(num_tasks + abs(base_idx))
            
            # Try every insertion position in the current route
            for pos in range(len(route) + 1):
                # Calculate arrival time and feasibility
                prev_node = origin_node if pos == 0 else str(route[pos-1])
                next_node = dest_node if pos == len(route) else str(route[pos])
                
                # Timing logic
                prev_finish_time = 0
                if pos > 0:
                    prev_task = route[pos-1]
                    prev_finish_time = current_sol.task_start_times[prev_task] + service_times[prev_task-1]
                
                travel_key = f"{prev_node}_{task_id}"
                if travel_key not in time_matrix: continue
                
                arrival_time = prev_finish_time + time_matrix[travel_key]
                start_time = max(arrival_time, tw_lower[task_id-1])
                
                # Time window and fuel check (simplified fuel check)
                if start_time <= tw_upper[task_id-1]:
                    # Check return to base feasibility
                    return_key = f"{task_id}_{next_node}"
                    if return_key in time_matrix:
                        cost = start_time - tw_lower[task_id-1] # Cost function: delay from earliest start
                        possible_insertions.append((cost, k, pos, start_time))
        
        # Sort insertions by cost
        possible_insertions.sort(key=lambda x: x[0])
        
        if not possible_insertions:
            regret = -1.0 # Cannot be assigned
        elif len(possible_insertions) == 1:
            regret = 2000.0 # High priority if only one spot exists
            best = possible_insertions[0]
            task_regrets.append((regret, task_id, best))
        else:
            regret = possible_insertions[1][0] - possible_insertions[0][0]
            best = possible_insertions[0]
            task_regrets.append((regret, task_id, best))

    if not task_regrets:
        return None, algorithm_data

    # 2. Select task with maximum regret
    task_regrets.sort(key=lambda x: x[0], reverse=True)
    best_regret_info = task_regrets[0]
    _, selected_task_id, (cost, tug_id, pos, start_time) = best_regret_info

    # 3. Return InsertTaskOperator
    from typing import Union
    # Re-importing inside for scope safety in some execution environments
    operator = InsertTaskOperator(
        tugboat_ids=[tug_id],
        task_id=selected_task_id,
        positions=[pos],
        start_time=start_time
    )
    
    return operator, algorithm_data
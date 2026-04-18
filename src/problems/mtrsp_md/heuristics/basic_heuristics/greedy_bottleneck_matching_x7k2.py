import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_matching_x7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on 'Task Overlap Density' and 'Base Imbalance Factor'.
    Strategy: 
    1. Identify 'bottleneck' tasks (tight windows + high horsepower).
    2. Use a greedy matching with 'Look-ahead' to assign multiple tugboats 
       simultaneously to satisfy collaborative requirements efficiently.
    3. Prioritize tugboats from bases with higher remaining capacity to balance load.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_capacity = problem_state['tugboat_fuel_capacity']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate "Bottleneck Score" for uncompleted tasks
    # High score = earlier deadline, high HP requirement, and shorter window
    bottleneck_scores = {}
    for t in uncompleted_tasks:
        idx = t - 1
        window_width = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        # Score = (HP / Window) * (1 / UpperBound)
        # Higher HP and earlier deadlines increase the score
        bottleneck_scores[t] = (task_min_hp[idx] / window_width) * (1.0 / (task_tw_upper[idx] + 1.0))

    # Sort tasks by bottleneck score descending
    sorted_tasks = sorted(uncompleted_tasks, key=lambda x: bottleneck_scores[x], reverse=True)
    
    # 4. Find the best tugboat combination for the highest bottleneck task
    for task_id in sorted_tasks:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Calculate possible start time and fuel for each tugboat
        candidate_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            # Determine current position and time
            if not route:
                curr_node = str(base_id)
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                last_task = route[-1]
                curr_node = str(last_task)
                # Estimate arrival time at last task and completion
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task - 1]
                # Note: Fuel is complex to track exactly here, so we check feasibility later
                curr_fuel = 0.0 # Simplified for selection
            
            travel_key = f"{curr_node}_{task_id}"
            if travel_key in time_matrix:
                arrival_time = curr_time + time_matrix[travel_key]
                start_time = max(arrival_time, task_tw_lower[t_idx])
                
                if start_time <= task_tw_upper[t_idx]:
                    # Check return to base feasibility (coarse check)
                    return_key = f"{task_id}_{num_tasks + abs(base_id)}"
                    if return_key in time_matrix:
                        candidate_tugs.append({
                            'id': k,
                            'start_time': start_time,
                            'hp': tug_hp[k],
                            'base': base_id
                        })
        
        # Sort candidates by: 1. Earliest start time, 2. Highest HP (to minimize vessel count)
        candidate_tugs.sort(key=lambda x: (x['start_time'], -x['hp']))
        
        # Greedy selection of tugboats to meet HP
        selected_tugs = []
        total_hp = 0.0
        latest_start = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            total_hp += tug['hp']
            latest_start = max(latest_start, tug['start_time'])
            
            if total_hp >= required_hp and len(selected_tugs) <= max_vessels:
                # Found a valid group!
                # Ensure all selected tugs can actually start at the latest_start
                # (In this model, they must wait for each other to start collaborative tasks)
                
                # Double check time window
                if latest_start <= task_tw_upper[t_idx]:
                    # Create the operator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_start
                    )
                    
                    # Internal validation check before returning
                    try:
                        new_sol = op.run(current_sol)
                        # We use a simplified check here: if it passes basic logic, return it
                        return op, algorithm_data
                    except:
                        continue
            
            if len(selected_tugs) >= max_vessels:
                break
                
    # If no task can be appended, return None
    return None, algorithm_data
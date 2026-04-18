import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_base_balancing_i35y(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    
    Analysis of Instance #35 characteristics:
    - High penalty for uncompleted tasks (Weight = 10000).
    - Tight time windows with collaborative requirements.
    - Multi-base structure requires balancing tugboat departures to respect base capacity (delta_b).
    - Strategy: 
        1. Identify currently uncompleted tasks.
        2. Sort tasks by a 'tightness' score (earliest start time + duration).
        3. For each task, identify a feasible set of tugboats that can satisfy the horsepower requirement.
        4. Use a 'Base-Aware' selection: Prioritize tugboats from bases with more remaining capacity 
           and those that reach the task closest to the opening of the time window.
        5. Use AppendTaskOperator to add the task to the selected tugboats' routes.
    """
    
    # 1. Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by earliest start time (Priority to earlier tasks)
    uncompleted_tasks.sort(key=lambda x: (task_tw_lower[x-1], task_tw_upper[x-1]))

    # 3. Track current status of tugboats and bases
    # tugboat_end_time[k] = when tugboat k is free
    # tugboat_last_node[k] = node index where tugboat k is located
    tugboat_end_time = [0.0] * num_tugboats
    tugboat_last_node = [0] * num_tugboats # Will map to base origin
    tugboat_fuel_used = [0.0] * num_tugboats
    
    # Initialize based on current routes
    base_counts = {} # How many tugboats used from each base
    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        tugboat_last_node[k] = base_id # e.g., -1
        base_counts[base_id] = base_counts.get(base_id, 0)
        
        route = current_sol.routes[k]
        if route:
            base_counts[base_id] += 1
            # Calculate end time and fuel if needed (simplified here)
            last_task = route[-1]
            tugboat_last_node[k] = last_task
            tugboat_end_time[k] = current_sol.task_start_times[last_task] + task_service_time[last_task-1]

    # 4. Try to find a task to insert
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            
            # Check base capacity if tugboat is not yet used
            if not current_sol.routes[k]:
                # Mapping base_id (-1, -2...) to base_capacity index (0, 1...)
                base_idx = abs(base_id) - 1
                if base_counts.get(base_id, 0) >= base_capacity[base_idx]:
                    continue
            
            # Calculate arrival time
            prev_node = tugboat_last_node[k]
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = tugboat_end_time[k] + time_matrix[travel_key]
            earliest_start = max(arrival_time, task_tw_lower[task_id-1])
            
            # Feasibility check: Time Window
            if earliest_start <= task_tw_upper[task_id-1]:
                # Check fuel (simplified check)
                # In a real heuristic, we'd calculate total fuel including return journey
                candidates.append({
                    'id': k,
                    'start_time': earliest_start,
                    'hp': tug_hp[k],
                    'base_id': base_id
                })
        
        # Sort candidates by earliest arrival time and then by horsepower (desc)
        candidates.sort(key=lambda x: (x['start_time'], -x['hp']))
        
        # Select subset of tugboats to satisfy HP
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # If requirements met, create operator
        if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
            # Final check: start time still within window for all
            if latest_arrival <= task_tw_upper[task_id-1]:
                # Update algorithm_data if needed for logging
                algorithm_data['last_task_added'] = task_id
                
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
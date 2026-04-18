import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_multi_base_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (and similar types).
    Focuses on 'Base-Task Affinity' and 'Collaborative Power Matching'.
    
    Instance 35 characteristics:
    - Multiple bases requiring balanced dispatching.
    - Potential for collaborative tasks (high task_min_horsepower).
    - Tight time windows requiring sequential efficiency.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of tugboats
    # tugboat_info[k] = (last_node, available_at_time, current_fuel_used)
    tugboat_info = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base[k]
        if not route:
            tugboat_info[k] = {'last_node': home_base, 'time': 0.0}
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
            tugboat_info[k] = {'last_node': last_task, 'time': finish_time}

    # 4. Scoring function for Task-Tugboat matching
    # We look for the "best" task to add based on time window urgency and base proximity
    best_task = None
    best_tugboats = []
    best_start_time = -1
    max_score = -float('inf')

    # Sort uncompleted tasks by urgency (earliest deadline)
    uncompleted_tasks.sort(key=lambda x: tw_lower[x-1])

    for task_id in uncompleted_tasks:
        # Requirements
        req_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            info = tugboat_info[k]
            travel_key = f"{info['last_node']}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            
            earliest_arrival = info['time'] + travel_time
            ready_time = max(earliest_arrival, tw_lower[task_id-1])
            
            if ready_time <= tw_upper[task_id-1] and ready_time + task_service_time[task_id-1] <= planning_horizon:
                # Calculate a "suitability score" for this tugboat
                # Preference: low travel time, close to start of time window
                idle_penalty = ready_time - info['time']
                suitability = - (travel_time * 1.5 + idle_penalty * 0.5)
                candidates.append((k, ready_time, suitability))
        
        if not candidates:
            continue
            
        # Try to satisfy horsepower requirement with best candidates
        candidates.sort(key=lambda x: x[2], reverse=True)
        
        selected_k = []
        current_hp = 0.0
        latest_ready = 0.0
        
        for k, r_time, _ in candidates:
            selected_k.append(k)
            current_hp += tugboat_hp[k]
            latest_ready = max(latest_ready, r_time)
            
            if current_hp >= req_hp:
                break
            if len(selected_k) >= max_vessels:
                break
        
        if current_hp >= req_hp:
            # Task can be completed. Calculate score for this task assignment
            # Score factors: Urgency (lower tw_lower), and Efficiency (lower latest_ready)
            urgency = 1.0 / (tw_lower[task_id-1] + 1.0)
            efficiency = 1.0 / (latest_ready + 1.0)
            # Bias toward tasks that use fewer tugboats to save resources
            resource_multiplier = 1.0 / (len(selected_k) + 0.5)
            
            score = (urgency * 10.0 + efficiency * 5.0) * resource_multiplier
            
            if score > max_score:
                max_score = score
                best_task = task_id
                best_tugboats = selected_k
                best_start_time = latest_ready

    # 5. Return Operator
    if best_task and best_tugboats:
        # Check if we should insert or append. For this greedy strategy, we append.
        # Ensure all selected tugboats are updated.
        operator = AppendTaskOperator(
            tugboat_ids=best_tugboats,
            task_id=best_task,
            start_time=best_start_time
        )
        return operator, algorithm_data

    # If no task can be added, return None
    return None, algorithm_data
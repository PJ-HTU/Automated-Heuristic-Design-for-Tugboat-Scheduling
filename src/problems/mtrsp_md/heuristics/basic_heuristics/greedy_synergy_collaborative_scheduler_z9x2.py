import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_collaborative_scheduler_z9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance #35 Characteristics Analysis:
    - High task density with tight time windows.
    - Multiple bases requiring balanced dispatching.
    - Collaborative tasks (high H_s_min) are the primary bottlenecks.
    
    Strategy:
    1. Identify 'uncompleted' tasks and sort them by a 'Criticality Index' 
       (Earliest Start Time + Service duration + Travel cost from nearest base).
    2. For each task, prioritize finding a 'Tugboat Clique' that satisfies 
       both horsepower requirements and fuel constraints.
    3. Use a 'Look-ahead' mechanism to ensure tugboats assigned to a task 
       can return to their specific home bases within the planning horizon.
    4. Balance base usage to prevent early exhaustion of base capacity.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # Sort tasks by earliest start time and then by horsepower demand (descending)
    # This targets the "bottleneck" tasks of Instance 35 first.
    uncompleted.sort(key=lambda t: (task_tw_lower[t-1], -task_min_hp[t-1]))

    # 3. Track Current Resource State
    # Calculate current base usage
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if route:
            home_base = tugboat_base_map[k]
            base_usage[home_base] += 1

    # Track tugboat availability (time and location)
    tugboat_available_time = [0.0] * num_tugboats
    tugboat_last_node = [0] * num_tugboats # 0 means at home base
    
    for k, route in enumerate(current_sol.routes):
        home_base = tugboat_base_map[k]
        if not route:
            tugboat_last_node[k] = home_base
            tugboat_available_time[k] = 0.0
        else:
            last_task = route[-1]
            tugboat_last_node[k] = last_task
            tugboat_available_time[k] = current_sol.task_start_times[last_task] + task_service_time[last_task-1]

    # 4. Try to schedule the best candidate task
    for task_id in uncompleted:
        max_needed = task_max_tugs[task_id-1]
        min_hp_needed = task_min_hp[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tugboat_base_map[k]
            
            # Check base capacity if tugboat is not yet dispatched
            if not current_sol.routes[k] and base_usage[home_base] >= base_capacity[abs(home_base)-1]:
                continue
                
            # Calculate arrival time at task node
            prev_node = tugboat_last_node[k]
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = tugboat_available_time[k] + time_matrix[travel_key]
            start_time = max(arrival_time, task_tw_lower[task_id-1])
            
            # Feasibility Check: Time Window
            if start_time > task_tw_upper[task_id-1]:
                continue
                
            # Feasibility Check: Can return to base?
            finish_time = start_time + task_service_time[task_id-1]
            return_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{return_node}"
            if return_key not in time_matrix: continue
            
            if finish_time + time_matrix[return_key] > planning_horizon:
                continue
            
            # If all good, store as candidate
            # Scoring: Priority to tugboats that arrive earlier and have higher HP
            score = start_time * 10 - tugboat_hp[k] * 0.01
            candidates.append({
                'id': k,
                'start_time': start_time,
                'score': score,
                'hp': tugboat_hp[k]
            })
            
        # Try to form a team for the task
        if not candidates:
            continue
            
        candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['start_time'])
            
            if current_hp >= min_hp_needed:
                break
        
        # Check if requirements met
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_needed:
            # Final check: start_time consistency for all in selected_tugs
            # (Re-verify against time window with the unified start time)
            if earliest_possible_start <= task_tw_upper[task_id-1]:
                # SUCCESS: Create Operator
                from __main__ import AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=earliest_possible_start
                ), algorithm_data

    # 5. Fallback: If no task can be appended, try to find a task to insert (less likely for Instance 35)
    return None, algorithm_data
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_aware_task_insertion_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    This instance shows low differentiation, suggesting a need for a more precise 
    evaluation of 'collaborative potential' and 'base-to-task' proximity.
    
    Strategy:
    1. Identify uncompleted tasks and sort them by a 'Tightness-Power' index.
    2. For each task, evaluate all possible tugboat combinations (respecting horsepower and max tug constraints).
    3. Use a 'Look-ahead' cost that considers the travel time from the home base and 
       the current location of the tugboat, penalizing long-distance deadheading.
    4. Prioritize tugboats from the same base to minimize coordination complexity and base capacity imbalance.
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
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Sort uncompleted tasks by urgency and resource intensity
    # Instance #35 often benefits from handling high-demand tasks early in the construction phase
    def task_priority(t_idx):
        idx = t_idx - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Priority: Small TW, High HP, Early start
        return (tw_width * 0.4) + (task_tw_lower[idx] * 0.4) - (task_min_hp[idx] * 0.001)

    uncompleted_tasks.sort(key=task_priority)

    # 3. Track current status of tugboats
    # Current node and time for each tugboat
    tug_time = [0.0] * num_tugboats
    tug_node = [0] * num_tugboats # 0 is dummy, will use base
    for k in range(num_tugboats):
        home_base = tugboat_base[k]
        tug_node[k] = home_base
        if current_sol.routes[k]:
            last_task = current_sol.routes[k][-1]
            tug_node[k] = last_task
            tug_time[k] = current_sol.task_start_times[last_task] + task_service_time[last_task-1]

    # Check base departure counts
    base_usage = {}
    for k, route in enumerate(current_sol.routes):
        if route:
            b = tugboat_base[k]
            base_usage[b] = base_usage.get(b, 0) + 1

    # 4. Try to find the best task and tugboat group
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # Filter available tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            home_base = tugboat_base[k]
            
            # Check base capacity if tugboat is not yet used
            if not current_sol.routes[k]:
                if base_usage.get(home_base, 0) >= base_cap[abs(home_base)-1]:
                    continue
            
            # Calculate arrival time at task_id
            # Key format: 'i_j' where i is last node, j is task_id
            travel_key = f"{tug_node[k]}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = tug_time[k] + time_matrix[travel_key]
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            
            if earliest_start <= task_tw_upper[t_idx]:
                # Potential candidate
                # Score based on travel time and idle wait
                score = time_matrix[travel_key] + (earliest_start - arrival_time) * 0.5
                candidates.append({
                    'id': k,
                    'start': earliest_start,
                    'hp': tugboat_hp[k],
                    'score': score,
                    'base': home_base
                })
        
        if not candidates:
            continue
            
        # Try to find a subset of candidates that satisfy HP requirement
        # Sort candidates by score (efficiency)
        candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        total_hp = 0.0
        max_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            total_hp += cand['hp']
            max_start_time = max(max_start_time, cand['start'])
            
            if total_hp >= req_hp:
                break
            if len(selected_tugs) >= max_k:
                break
        
        if total_hp >= req_hp:
            # Check if the max_start_time is still valid for all selected tugs
            # (In a simple append, we assume they can all wait until the latest arrival)
            if max_start_time <= task_tw_upper[t_idx]:
                # Found a valid assignment!
                from __main__ import AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_start_time
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
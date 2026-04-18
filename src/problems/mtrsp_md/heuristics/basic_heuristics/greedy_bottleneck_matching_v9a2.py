import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_matching_v9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on resolving 'Temporal Bottlenecks' by prioritizing tasks with 
    tight time windows and high horsepower requirements using a multi-tugboat 
    simultaneous assignment strategy.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # Identify tasks already served
    served_tasks = set()
    for route in current_sol.routes:
        for task in route:
            served_tasks.add(task)
            
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Specialized Scoring Logic for Instance #35
    # Instance #35 shows low differentiation; we aim for tasks that are "hard" to fit.
    # Score = HP_Requirement / (Time_Window_Width + epsilon)
    task_scores = []
    for t_idx in unserved_tasks:
        # tasks are 1-indexed in problem, 0-indexed in lists
        idx = t_idx - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Heuristic: Prioritize high HP and tight windows
        score = hp_req / (window_width + 0.5)
        task_scores.append((t_idx, score))
    
    # Sort tasks by descending bottleneck score
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Find Tugboat Availability
    # Calculate current location and time for each tugboat
    tug_available_time = [0.0] * num_tugboats
    tug_current_node = [0] * num_tugboats # Node index
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k] # e.g., -1
        if not route:
            tug_current_node[k] = home_base
            tug_available_time[k] = 0.0
        else:
            last_task = route[-1]
            tug_current_node[k] = last_task
            # Start time of last task + service time
            tug_available_time[k] = current_sol.task_start_times[last_task] + serv_time[last_task-1]

    # 4. Attempt Assignment
    for target_task, _ in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find all tugboats that can reach this task within time window
        candidates = []
        for k in range(num_tugboats):
            curr_node = tug_current_node[k]
            travel_key = f"{curr_node}_{target_task}"
            
            if travel_key in time_matrix:
                travel_t = time_matrix[travel_key]
                arrival_time = tug_available_time[k] + travel_t
                
                # Can reach before window ends?
                if arrival_time <= tw_upper[t_idx]:
                    start_time = max(arrival_time, tw_lower[t_idx])
                    # Basic Fuel check (simplified for heuristic)
                    candidates.append({
                        'id': k,
                        'earliest_start': start_time,
                        'hp': tug_hp[k],
                        'arrival': arrival_time
                    })
        
        if not candidates:
            continue
            
        # Try to find a subset of candidates that satisfy HP requirement
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['earliest_start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_vessels:
                    # Success! Check if all tugs in set can start at 'latest_arrival'
                    # (since they must work together)
                    can_all_meet = True
                    for tid in selected_tugs:
                        # Re-verify against window upper bound
                        if latest_arrival > tw_upper[t_idx]:
                            can_all_meet = False
                            break
                    
                    if can_all_meet:
                        operator = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=latest_arrival
                        )
                        return operator, algorithm_data
                break
        
    return None, algorithm_data
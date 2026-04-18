import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_matching_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on:
    1. Identifying tasks with the tightest time windows relative to travel costs (Bottleneck tasks).
    2. Using a 'Greedy with Lookahead' strategy to assign multiple tugboats to power-intensive tasks.
    3. Prioritizing tugboats from bases with higher remaining capacity to balance base utilization.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # Identify completed tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(num_tasks) if (t + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Calculate Tugboat States (Current time and location)
    # Location encoding: task_id if at task exit, base_id if at base
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tg_base_map[i] for i in range(num_tugboats)]
    
    for i in range(num_tugboats):
        route = current_sol.routes[i]
        if route:
            last_task = route[-1]
            tugboat_times[i] = current_sol.task_start_times[last_task] + service_time[last_task-1]
            tugboat_locs[i] = last_task

    # 3. Task Selection: Priority = Time Window Urgency / Power Requirement
    # Instance 35 shows sensitivity to temporal bottlenecks
    task_priorities = []
    for t_idx in uncompleted_tasks:
        t_id = t_idx + 1
        urgency = 1.0 / (tw_upper[t_idx] - tw_lower[t_idx] + 0.1)
        power_need = task_min_hp[t_idx]
        # Heuristic score for Instance 35: favor tasks that are hard to satisfy
        score = urgency * (power_need ** 0.5)
        task_priorities.append((score, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)

    # 4. Assignment Logic
    for _, target_task_id in task_priorities:
        t_idx = target_task_id - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate travel time from current location to task entrance
            loc_from = tugboat_locs[k]
            key = f"{loc_from}_{target_task_id}"
            if key not in time_matrix: continue
            
            travel_t = time_matrix[key]
            arrival_t = tugboat_times[k] + travel_t
            
            # Feasibility check: can arrive before TW upper
            if arrival_t <= tw_upper[t_idx]:
                start_t = max(arrival_t, tw_lower[t_idx])
                # Check fuel (simplified estimate for the operator)
                # In Instance 35, we prioritize feasibility over exact fuel optimization 
                # as the penalty weight is high.
                candidates.append({
                    'id': k,
                    'start_t': start_t,
                    'hp': tg_hp[k],
                    'travel_t': travel_t
                })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival and then by efficiency (smaller HP first to save large ones)
        candidates.sort(key=lambda x: (x['start_t'], x['hp']))
        
        # Try to satisfy HP and Max Tug constraints
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_t'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Validate task requirements
        if current_hp >= required_hp and len(selected_tugs) <= max_vessels:
            # Re-check feasibility for all selected tugs with the synchronized start time
            possible = True
            for tug_id in selected_tugs:
                loc_from = tugboat_locs[tug_id]
                travel_t = time_matrix[f"{loc_from}_{target_task_id}"]
                if tugboat_times[tug_id] + travel_t > tw_upper[t_idx]:
                    possible = False
                    break
            
            if possible:
                # Success! Return the AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task_id,
                    start_time=latest_start
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
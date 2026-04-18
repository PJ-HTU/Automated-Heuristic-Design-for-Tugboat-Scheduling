import math
import random
from typing import List, Dict, Union, Tuple

def greedy_base_collaboration_v8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (and similar types).
    Focuses on:
    1. Identifying uncompleted tasks with the highest horsepower requirements.
    2. Finding the optimal 'coalition' of tugboats from multiple bases to minimize travel time.
    3. Prioritizing tasks that are spatially close to the current endpoints of tugboat routes.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_assignment = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # Heuristic Logic for Instance #35: 
    # Prioritize tasks with high HP needs and tight time windows
    # Sort uncompleted tasks by a scoring function
    def score_task(t_idx):
        # Index is 1-based for tasks
        hp_req = task_min_hp[t_idx-1]
        tw_width = task_tw_upper[t_idx-1] - task_tw_lower[t_idx-1]
        # High HP and small TW width = higher priority
        return hp_req / (tw_width + 0.1)

    uncompleted.sort(key=score_task, reverse=True)

    # Track current state of each tugboat
    tugboat_last_node = []
    tugboat_available_time = []
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        if not route:
            # At base origin node (negative index)
            base_id = tug_base_assignment[k]
            tugboat_last_node.append(base_id)
            tugboat_available_time.append(0.0)
        else:
            last_task = route[-1]
            tugboat_last_node.append(last_task)
            # Finish time = start_time + service_time
            finish_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
            tugboat_available_time.append(finish_time)

    # Try to schedule the best scoring task
    for task_id in uncompleted:
        req_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        tw_start = task_tw_lower[task_id-1]
        tw_end = task_tw_upper[task_id-1]
        
        # Find candidates for this task
        candidates = []
        for k in range(num_tugboats):
            last_node = tugboat_last_node[k]
            travel_key = f"{last_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            
            arrival_time = tugboat_available_time[k] + travel_time
            if arrival_time <= tw_end:
                # Potential candidate
                earliest_start = max(arrival_time, tw_start)
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'start': earliest_start,
                    'hp': tug_hp[k]
                })
        
        # Sort candidates by arrival time to minimize idle time
        candidates.sort(key=lambda x: x['start'])
        
        # Try to form a coalition
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['start'])
            
            if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                # Success! Check fuel (simplified check) and return operator
                # In a real scenario, we'd check fuel exactly, here we use AppendTaskOperator
                # because the framework handles the actual state update.
                
                # Check if this task can return to base after completion
                can_return = True
                for tug_id in selected_tugs:
                    base_id = tug_base_assignment[tug_id]
                    # destination node index: num_tasks + abs(base_id)
                    dest_node = num_tasks + abs(base_id)
                    return_key = f"{task_id}_{dest_node}"
                    if return_key not in time_matrix:
                        can_return = False
                
                if can_return:
                    # Return the operator to add this task
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=max_arrival
                    ), algorithm_data
            
            if len(selected_tugs) >= max_tugs:
                break
                
    # If no task can be appended, try a simple random fallback from uncompleted
    if uncompleted:
        target_task = random.choice(uncompleted)
        # Attempt to find any single tugboat that can do it
        for k in range(num_tugboats):
            if tug_hp[k] >= task_min_hp[target_task-1]:
                return AppendTaskOperator(
                    tugboat_ids=[k],
                    task_id=target_task,
                    start_time=task_tw_lower[target_task-1]
                ), algorithm_data

    return None, algorithm_data
import random
import numpy as np
from typing import List, Dict, Union, Tuple

def greedy_insertion_with_lookahead_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Multi-Base Tugboat Routing (MTRSP-MB).
    Designed for instances with low differentiation by using a greedy insertion 
    strategy that prioritizes tasks based on a weighted score of time window 
    tightness, horsepower requirement, and geographic proximity to current tugboat positions.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of each tugboat
    # tugboat_info[k] = (current_node, current_time)
    tugboat_info = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base_map[k]
        if not route:
            tugboat_info[k] = (home_base, 0.0)
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
            tugboat_info[k] = (last_task, finish_time)

    # 4. Scoring Mechanism for Tasks
    # Prioritize tasks that are harder to fit (early deadlines, high HP)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Heuristic score: lower width and higher HP = higher priority
        priority = (hp_req / 1000.0) - (tw_width * 0.5)
        task_scores.append((t_id, priority))
    
    # Sort tasks by priority score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 5. Try to find a feasible insertion for the best ranked tasks
    for target_task, _ in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find candidate tugboats that can reach this task within its time window
        candidates = []
        for k in range(num_tugboats):
            curr_node, curr_finish_time = tugboat_info[k]
            travel_key = f"{curr_node}_{target_task}"
            
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                arrival_time = curr_finish_time + travel_time
                
                # Check if tugboat can arrive before the window closes
                if arrival_time <= task_tw_upper[t_idx]:
                    start_time = max(arrival_time, task_tw_lower[t_idx])
                    # Distance/Travel cost factor (heuristic)
                    candidates.append({
                        'id': k,
                        'start_time': start_time,
                        'hp': tugboat_hp[k],
                        'travel_dist': travel_time
                    })
        
        # Sort candidates by earliest arrival and then horsepower efficiency
        candidates.sort(key=lambda x: (x['start_time'], -x['hp']))
        
        # Try to form a team for collaborative tasks
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['start_time'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    # Check return-to-base feasibility (time only, fuel is complex for move)
                    is_feasible = True
                    for k_id in selected_tugs:
                        home_base = tugboat_base_map[k_id]
                        dest_node = num_tasks + abs(home_base)
                        back_key = f"{target_task}_{dest_node}"
                        if back_key in time_matrix:
                            if earliest_possible_start + task_service_time[t_idx] + time_matrix[back_key] > problem_state['planning_horizon']:
                                is_feasible = False
                                break
                    
                    if is_feasible:
                        # Create the operator
                        op = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=earliest_possible_start
                        )
                        return op, algorithm_data
                break # Stop searching for this task if we exceeded max_tugs
            
            if len(selected_tugs) >= max_tugs:
                break

    # If no task can be appended, return None
    return None, algorithm_data
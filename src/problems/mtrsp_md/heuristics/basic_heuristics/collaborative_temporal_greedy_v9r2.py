import random
import math
from typing import List, Dict, Union, Tuple

def collaborative_temporal_greedy_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for MTRSP-MB designed for instances with high task overlap 
    and multi-base constraints. It focuses on satisfying collaborative horsepower 
    requirements by matching tasks with the most 'temporally and spatially compatible' 
    group of tugboats from various bases.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks (1-indexed)
    completed_tasks = set()
    for route in current_sol.routes:
        for t_id in route:
            completed_tasks.add(t_id)
    
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate tugboat availability (current end time and location)
    # Location represented as: task_id (1..n) or base_id (-1..-p)
    tug_end_times = [0.0] * num_tugboats
    tug_locations = [0] * num_tugboats # index in tug_locations
    
    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        if not current_sol.routes[k]:
            tug_end_times[k] = 0.0
            tug_locations[k] = base_id
        else:
            last_task = current_sol.routes[k][-1]
            tug_end_times[k] = current_sol.task_start_times[last_task] + service_times[last_task-1]
            tug_locations[k] = last_task

    # 4. Sort uncompleted tasks by a "Priority Score"
    # Priority = Earliest Start Time + 0.5 * Duration (Earliest Deadline First variant)
    def get_priority(t_id):
        return tw_lower[t_id-1] + 0.2 * tw_upper[t_id-1]
    
    uncompleted_tasks.sort(key=get_priority)

    # 5. Try to find a feasible assignment for the highest priority task
    best_op = None
    
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate arrival time
            loc_from = tug_locations[k]
            key = f"{loc_from}_{task_id}"
            travel_time = time_matrix.get(key, 1e6)
            
            arrival_time = tug_end_times[k] + travel_time
            earliest_start = max(arrival_time, tw_lower[idx])
            
            # Check if feasible for this specific tugboat
            if earliest_start <= tw_upper[idx]:
                # Check fuel (simplified heuristic check)
                # In a real scenario, we'd calculate base return fuel too
                candidates.append({
                    'id': k,
                    'earliest_start': earliest_start,
                    'hp': tug_hp[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest start time primarily, then horsepower
        candidates.sort(key=lambda x: (x['earliest_start'], -x['hp']))
        
        # Try to form a team
        team = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            team.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['earliest_start'])
            
            if current_hp >= min_hp_req:
                break
            if len(team) >= max_tugs_allowed:
                break
        
        # Check if team is valid
        if current_hp >= min_hp_req and len(team) <= max_tugs_allowed:
            # Check if all members can return to base after the task
            valid_team = True
            for k_id in team:
                # Time after service
                time_after = max_arrival + service_times[idx]
                # Return to home base
                base_id = tug_base_map[k_id]
                dest_node = num_tasks + abs(base_id)
                return_key = f"{task_id}_{dest_node}"
                return_time = time_matrix.get(return_key, 1e6)
                
                if time_after + return_time > problem_state['planning_horizon']:
                    valid_team = False
                    break
            
            if valid_team:
                # Found a valid assignment!
                best_op = AppendTaskOperator(
                    tugboat_ids=team,
                    task_id=task_id,
                    start_time=max_arrival
                )
                break # Exit task loop

    return best_op, algorithm_data
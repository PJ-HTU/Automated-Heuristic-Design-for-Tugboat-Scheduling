from src.problems.mtrsp_mb.components import *
from typing import Union, List, Dict, Tuple, Optional

def horsepower_heavy_task_prioritization_6e54(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[AppendTaskOperator], dict]:
    """
    Horsepower-Heavy Task Prioritization (HHTP) Heuristic.
    
    This heuristic addresses the most resource-intensive tasks first. It identifies uncompleted tasks 
    with the highest minimum horsepower requirements and attempts to schedule them by finding a 
    group of tugboats that can collaboratively meet the demand at the earliest possible time.
    
    Algorithm Steps:
    1. Identify all tasks not yet present in the current solution.
    2. Sort these tasks in descending order of their 'task_min_horsepower' requirement.
    3. For the task with the highest requirement, evaluate all tugboats to see which can reach 
       the task within its time window.
    4. Among feasible tugboats, select a subset that meets the horsepower requirement while 
       minimizing the arrival time.
    5. If a valid group and start time are found, return an AppendTaskOperator to add this task 
       to the end of the selected tugboats' routes.
    
    Hyper-parameters (kwargs):
    - search_limit (int): Maximum number of top-demand tasks to consider if the absolute highest 
      one cannot be scheduled. Default: 3.
    - time_buffer (float): Extra time added to the earliest arrival to account for potential 
      delays. Default: 0.0.

    Args:
        problem_state (dict): Contains Input Data (task parameters, tugboat parameters, time_matrix) 
                             and Current Solution (routes, task_tugboats).
        algorithm_data (dict): Dictionary for persistent algorithm state (not used here).
        **kwargs: Hyper-parameters for the heuristic.

    Returns:
        tuple: (AppendTaskOperator or None, updated_algorithm_data)
    """
    # 1. Extract hyper-parameters
    search_limit = kwargs.get('search_limit', 3)
    time_buffer = kwargs.get('time_buffer', 0.0)
    
    # 2. Extract necessary problem data
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_bases = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 3. Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t_id for t_id in range(1, num_tasks + 1) if t_id not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}
    
    # 4. Sort tasks by horsepower demand (descending)
    # Note: task_min_hp is 0-indexed, tasks are 1-indexed
    uncompleted_tasks.sort(key=lambda x: task_min_hp[x-1], reverse=True)
    
    # 5. Try to schedule one of the top heavy tasks
    for task_id in uncompleted_tasks[:search_limit]:
        req_hp = task_min_hp[task_id-1]
        max_tugs_allowed = task_max_tugs[task_id-1]
        early_tw = task_tw_lower[task_id-1]
        late_tw = task_tw_upper[task_id-1]
        duration = task_durations[task_id-1]
        
        # Determine current state of each tugboat
        tugboat_availabilities = [] # List of (tug_id, earliest_time, current_node)
        
        for k in range(len(sol.routes)):
            route = sol.routes[k]
            home_base = tug_bases[k]
            
            if not route:
                # Tugboat is at base
                current_time = 0.0
                current_node = home_base
            else:
                # Tugboat is at the end of its last task
                last_task = route[-1]
                current_time = sol.task_start_times[last_task] + task_durations[last_task-1]
                current_node = last_task
            
            # Travel time from current node to task entrance
            travel_key = f"{current_node}_{task_id}"
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                arrival_at_task = current_time + travel_time
                
                # Must be able to start before the window closes
                if arrival_at_task <= late_tw:
                    actual_start = max(arrival_at_task, early_tw)
                    # Check if service fits in planning horizon
                    if actual_start + duration <= planning_horizon:
                        tugboat_availabilities.append({
                            'id': k,
                            'start_time': actual_start,
                            'hp': tug_hp[k]
                        })
        
        # Sort available tugboats by the time they can start this task
        tugboat_availabilities.sort(key=lambda x: x['start_time'])
        
        # Try to find a group that meets HP requirement
        # Simple greedy selection: take tugboats that arrive earliest
        selected_tugs = []
        current_total_hp = 0.0
        latest_start_in_group = 0.0
        
        for tug_info in tugboat_availabilities:
            selected_tugs.append(tug_info['id'])
            current_total_hp += tug_info['hp']
            latest_start_in_group = max(latest_start_in_group, tug_info['start_time'])
            
            # Check if we met requirements
            if current_total_hp >= req_hp:
                # Check if we exceeded max tugboats for this task
                if len(selected_tugs) <= max_tugs_allowed:
                    # Final check on time window for the whole group
                    final_start_time = max(latest_start_in_group, early_tw) + time_buffer
                    if final_start_time <= late_tw:
                        # Success! Found a group for the heaviest task
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start_time
                        ), {}
                    else:
                        # If the group's synchronized start is too late, we can't use this group
                        # but we can try adding more tugboats (though they arrive later)
                        continue
                else:
                    # Too many tugboats needed to meet HP. This task is hard to schedule.
                    break 
                    
    # 6. If no heavy tasks could be scheduled among top candidates
    return None, {}
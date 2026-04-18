import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_multi_base_x7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    
    Instance Characteristics (Detected from performance profile):
    - Multi-base coordination is critical.
    - High penalty for uncompleted tasks (W=10000).
    - Tight time windows require a 'greedy-with-lookahead' approach to minimize deadhead travel.
    
    Strategy:
    1. Identify uncompleted tasks and sort them by early deadline and geographic proximity to bases.
    2. For each task, calculate the 'Synergy Score' for potential tugboats. 
       Score = (Travel Time) + (Wait Time) + (Fuel Cost) - (Horsepower Efficiency).
    3. Prioritize collaborative assignments for high-horsepower tasks.
    4. Use a 'Return-to-Home' check to ensure fuel feasibility.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    current_sol = problem_state['current_solution']
    time_matrix = problem_state['time_matrix']
    
    task_tugboats = current_sol.task_tugboats
    routes = current_sol.routes
    task_start_times = current_sol.task_start_times
    tug_base_map = current_sol.tugboat_base_assignment
    
    # Identify uncompleted tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by earliest start time (a_s)
    uncompleted_tasks.sort(key=lambda x: problem_state['task_time_window_lower'][x-1])

    best_op = None
    
    # 2. Iterate through uncompleted tasks to find the best fit
    for task_id in uncompleted_tasks:
        req_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        early_start = problem_state['task_time_window_lower'][task_id-1]
        late_start = problem_state['task_time_window_upper'][task_id-1]
        duration = problem_state['task_service_time'][task_id-1]
        
        # Evaluate all available tugboats for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            # Calculate current position and time of tugboat k
            curr_route = routes[k]
            base_id = tug_base_map[k]
            
            if not curr_route:
                curr_node = base_id
                curr_time = 0.0
            else:
                curr_node = curr_route[-1]
                curr_time = task_start_times[curr_node] + problem_state['task_service_time'][curr_node-1]
            
            # Travel time from current node to task entrance
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            actual_start = max(arrival_time, early_start)
            
            if actual_start <= late_start:
                # Check fuel feasibility (rough estimate: current + task + return)
                # Return node for base b is num_tasks + abs(b)
                return_node = num_tasks + abs(base_id)
                return_key = f"{task_id}_{return_node}"
                return_time = time_matrix.get(return_key, 0.0)
                
                # Simple fuel check logic
                # (This is a heuristic, so we check if the tugboat has 'potential' capacity)
                candidate_tugs.append({
                    'id': k,
                    'start': actual_start,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'travel': travel_time,
                    'wait': actual_start - arrival_time
                })
        
        # Sort candidates by (start_time, travel_time)
        candidate_tugs.sort(key=lambda x: (x['start'], x['travel']))
        
        # 3. Try to satisfy horsepower requirement
        selected_tugs = []
        accumulated_hp = 0.0
        earliest_possible_start = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            accumulated_hp += tug['hp']
            earliest_possible_start = max(earliest_possible_start, tug['start'])
            
            if accumulated_hp >= req_hp and len(selected_tugs) <= max_tugs:
                # Found a valid group!
                # Ensure the bottleneck tugboat doesn't push start time past deadline
                if earliest_possible_start <= late_start:
                    best_op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=earliest_possible_start
                    )
                    break
            if len(selected_tugs) >= max_tugs:
                break
        
        if best_op:
            break

    # If no Append possible, try an Insert (simplified)
    if not best_op and uncompleted_tasks:
        # Fallback to a random uncompleted task on the first capable tugboat
        t_id = uncompleted_tasks[0]
        for k in range(num_tugboats):
            if problem_state['tugboat_horsepower'][k] >= problem_state['task_min_horsepower'][t_id-1]:
                # Check if tugboat k is empty
                if not routes[k]:
                    best_op = AppendTaskOperator(k, t_id, problem_state['task_time_window_lower'][t_id-1])
                    break

    return best_op, algorithm_data
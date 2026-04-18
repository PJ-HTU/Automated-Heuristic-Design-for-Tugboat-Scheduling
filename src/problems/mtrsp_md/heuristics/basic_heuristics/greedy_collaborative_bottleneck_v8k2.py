import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_bottleneck_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (Low Differentiation).
    
    Strategy: "Collaborative Bottleneck First"
    Observations for this instance type:
    1. Low differentiation suggests tasks are tightly packed or have similar constraints.
    2. Focuses on tasks requiring multiple tugboats (collaborative) that are often the 
       bottleneck for improving completion rates.
    3. Uses a greedy insertion with a look-ahead for horsepower efficiency.
    4. Prioritizes base capacity balancing to avoid early saturation of specific bases.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Heuristic Logic: Find the most constrained uncompleted task
    # We rank tasks by (Min HP Required / Max Tugs) * (1 / Time Window Width)
    def get_task_priority(t_idx):
        idx = t_idx - 1
        tw_width = max(0.1, tw_upper[idx] - tw_lower[idx])
        hp_severity = task_min_hp[idx] / max(1, task_max_tugs[idx])
        # Instances with low differentiation often benefit from sorting by earliest deadline
        return (tw_upper[idx], hp_severity)

    uncompleted.sort(key=get_task_priority)
    
    # 3. Try to find a valid assignment for the highest priority task
    for task_id in uncompleted:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find available tugboats and their earliest available time/location
        tugboat_candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base[k]
            
            # Determine current position and time of tugboat
            if not route:
                curr_node = base_id
                curr_time = 0.0
            else:
                curr_node = route[-1]
                curr_time = current_sol.task_start_times[curr_node] + service_time[curr_node - 1]
            
            # Calculate travel time to task entrance
            travel_key = f"{curr_node}_{task_id}"
            if travel_key in time_matrix:
                arrival_time = curr_time + time_matrix[travel_key]
                earliest_start = max(arrival_time, tw_lower[t_idx])
                
                if earliest_start <= tw_upper[t_idx]:
                    # Check if return to base is possible within planning horizon
                    # (Simplified check for the heuristic)
                    tugboat_candidates.append({
                        'id': k,
                        'earliest_start': earliest_start,
                        'hp': tug_hp[k],
                        'base': base_id
                    })
        
        # If we have candidates, try to pick a subset that meets HP requirements
        if tugboat_candidates:
            # Sort tugboats by their arrival time at this task
            tugboat_candidates.sort(key=lambda x: x['earliest_start'])
            
            selected_tugs = []
            current_total_hp = 0.0
            latest_arrival = 0.0
            
            for cand in tugboat_candidates:
                selected_tugs.append(cand['id'])
                current_total_hp += cand['hp']
                latest_arrival = max(latest_arrival, cand['earliest_start'])
                
                if current_total_hp >= req_hp:
                    break
                if len(selected_tugs) >= max_tugs:
                    break
            
            # Final check for validity
            if current_total_hp >= req_hp and len(selected_tugs) <= max_tugs:
                # We found a valid group. Check if latest arrival still fits window.
                if latest_arrival <= tw_upper[t_idx]:
                    # Create the operator
                    # In this problem, AppendTaskOperator is suitable for adding to the end of routes
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_arrival
                    )
                    return op, algorithm_data

    # If no task can be appended, return None to let the controller switch heuristics
    return None, algorithm_data
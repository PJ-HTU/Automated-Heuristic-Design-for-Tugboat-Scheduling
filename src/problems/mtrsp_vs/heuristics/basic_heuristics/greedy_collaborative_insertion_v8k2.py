import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_collaborative_insertion_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for instances with low algorithmic differentiation.
    It focuses on maximizing task coverage through a collaborative "tugboat-bundling" 
    approach, specifically targeting tasks with high horsepower requirements that 
    often act as bottlenecks in Instance #6.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    dist_matrix = problem_state['distance_matrix']
    speed_values = problem_state['speed_values']
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Calculate Current Tugboat Status (Last Node and Available Time)
    # Node -1 is depot start, num_tasks is depot end
    tug_end_times = [0.0] * num_tugs
    tug_last_nodes = [-1] * num_tugs # -1 represents depot 0
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            # Time when service ends at last task
            start_t = current_sol.task_start_times[last_task]
            speed_idx = current_sol.task_service_speeds[last_task]
            service_time = task_dist[last_task-1] / speed_values[speed_idx]
            tug_end_times[k] = start_t + service_time
            tug_last_nodes[k] = last_task

    # 4. Specialized Logic: Sort tasks by a "Bottleneck Score"
    # For Instance 6, we prioritize tasks that have tight windows but high HP requirements
    def get_bottleneck_score(tid):
        idx = tid - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Higher score = more critical
        return hp_req / (window_width + 0.1)

    unsolved_tasks.sort(key=get_bottleneck_score, reverse=True)

    # 5. Attempt Insertion with Collaborative Tugboats
    for target_task in unsolved_tasks:
        idx = target_task - 1
        max_k = task_max_tugs[idx]
        min_hp_req = task_min_hp[idx]
        
        # Find candidate tugboats that can reach this task within TW
        candidates = []
        for k in range(num_tugs):
            last_node = tug_last_nodes[k]
            key = f"0_{target_task}" if last_node == -1 else f"{last_node}_{target_task}"
            
            if key not in dist_matrix: continue
            
            dist = dist_matrix[key]
            # Try medium speed (index 1) for transit
            transit_time = dist / speed_values[1]
            arrival_time = tug_end_times[k] + transit_time
            
            if arrival_time <= task_tw_upper[idx]:
                earliest_start = max(arrival_time, task_tw_lower[idx])
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'earliest_start': earliest_start
                })
        
        if not candidates:
            continue
            
        # Sort candidates by HP (descending) to satisfy requirement with fewer tugs
        candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_tugs = []
        current_hp_sum = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp_sum += cand['hp']
            latest_arrival = max(latest_arrival, cand['earliest_start'])
            
            if current_hp_sum >= min_hp_req:
                break
            if len(selected_tugs) >= max_k:
                break
        
        # Check if selection is valid
        if current_hp_sum >= min_hp_req and len(selected_tugs) <= max_k:
            # Service speed: try medium (1)
            service_speed = 1
            
            # Create the operator
            # transit_speeds_to: level 1 (medium) for all
            # transit_speeds_from: level 1 (medium) for all back to depot
            from AppendTaskOperator import AppendTaskOperator
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task,
                start_time=latest_arrival,
                service_speed=service_speed,
                transit_speeds_to=[1] * len(selected_tugs),
                transit_speeds_from=[1] * len(selected_tugs)
            )
            return op, algorithm_data

    return None, algorithm_data
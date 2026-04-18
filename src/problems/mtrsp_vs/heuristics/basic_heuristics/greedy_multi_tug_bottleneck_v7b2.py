import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_multi_tug_bottleneck_v7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on high-horsepower tasks that often act as bottlenecks in low-differentiation instances.
    It prioritizes tasks with the narrowest feasible time windows and matches them with 
    the most fuel-efficient tugboat combinations that satisfy HP requirements.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    dist_matrix = problem_state['distance_matrix']
    speed_values = problem_state['speed_values']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify candidate tasks (unsolved)
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Calculate "Bottleneck Score" for unsolved tasks
    # Higher score = more critical to solve early.
    # Factors: HP requirement, Time window tightness, and Distance.
    task_scores = []
    for tid in unsolved_tasks:
        idx = tid - 1
        tw_width = task_tw_u[idx] - task_tw_l[idx]
        hp_req = task_min_hp[idx]
        # Normalize HP by average tug HP
        hp_severity = hp_req / (sum(tug_hp) / num_tugs)
        # Narrower windows and higher HP requirements increase priority
        score = hp_severity / (tw_width + 0.1)
        task_scores.append((score, tid))
    
    # Sort tasks by bottleneck score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Try to find an insertion for the highest priority task
    for _, target_task_id in task_scores:
        idx = target_task_id - 1
        max_needed = task_max_tugs[idx]
        min_hp_needed = task_min_hp[idx]
        
        # Determine current location and time for all tugboats
        tugboat_status = [] # List of (tug_id, last_node, available_time, fuel_used)
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1 # -1 represents depot 0
            
            # Calculate arrival time at last node
            if last_node == -1:
                avail_time = 0.0
            else:
                # Use current solution's start time + service time
                s_speed = current_sol.task_service_speeds[last_node]
                service_time = task_dist[last_node-1] / speed_values[s_speed]
                avail_time = current_sol.task_start_times[last_node] + service_time
            
            # Simple fuel efficiency heuristic: tugs with lower alpha are preferred
            efficiency = tug_alpha[k]
            tugboat_status.append({
                'id': k,
                'last_node': last_node,
                'avail_time': avail_time,
                'hp': tug_hp[k],
                'efficiency': efficiency
            })

        # 5. Filter tugboats that can reach the task within time window
        # We test medium speed (index 1) for transit as a baseline
        transit_speed_idx = 1
        v_transit = speed_values[transit_speed_idx]
        
        candidates = []
        for status in tugboat_status:
            k = status['id']
            from_node = status['last_node']
            dist_key = f"0_{target_task_id}" if from_node == -1 else f"{from_node}_{target_task_id}"
            
            if dist_key in dist_matrix:
                travel_dist = dist_matrix[dist_key]
                travel_time = travel_dist / v_transit
                earliest_arrival = status['avail_time'] + travel_time
                
                if earliest_arrival <= task_tw_u[idx]:
                    # Feasible tugboat candidate
                    candidates.append({
                        'id': k,
                        'arrival': earliest_arrival,
                        'hp': status['hp'],
                        'efficiency': status['efficiency']
                    })
        
        # 6. Select the best combination of tugboats to satisfy HP
        # Sort candidates by efficiency (alpha) then by arrival time
        candidates.sort(key=lambda x: (x['efficiency'], x['arrival']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= min_hp_needed:
                break
        
        # Check if we met requirements
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_needed:
            # Found a valid group! 
            # Start time is max(earliest_arrival, task_tw_l)
            actual_start_time = max(latest_arrival, task_tw_l[idx])
            
            # Use medium speed (1) for service to balance fuel/time
            service_speed_idx = 1 
            
            # Construct the operator
            from .operators import AppendTaskOperator
            
            # We need to provide transit speeds 'to' for each tug
            # In this heuristic, we used medium (1)
            transit_speeds_to = [transit_speed_idx] * len(selected_tugs)
            
            # Transit 'from' to depot is default 1 in AppendTaskOperator
            
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task_id,
                start_time=actual_start_time,
                service_speed=service_speed_idx,
                transit_speeds_to=transit_speeds_to
            )
            
            return op, algorithm_data

    # If no task could be appended
    return None, algorithm_data
import math
from typing import List, Dict, Tuple, Union, Optional

def adaptive_greedy_collaborative_insertion_z9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #26 characterized by low algorithmic differentiation.
    
    Strategy: "Adaptive Collaborative Insertion with Time-Window Tension Balancing".
    This heuristic focuses on maximizing task execution by identifying tasks with the 
    highest 'collaborative potential'—those that can be satisfied by combining 
    high-HP tugboats with low-HP tugboats, while specifically targeting 
    the tightest time windows first.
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
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    solution = problem_state['current_solution']
    
    # 2. Identify unsolved tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Task Prioritization: Focus on tasks with narrow windows and high HP requirements
    # For Instance #26, balancing the HP supply is key.
    task_scores = []
    for t_id in unsolved_tasks:
        idx = t_id - 1
        window_width = task_tw_u[idx] - task_tw_l[idx]
        hp_req = task_min_hp[idx]
        # Score: Lower window width and higher HP requirement get priority
        # We also factor in the distance to the depot (early tasks)
        depot_dist = dist_matrix.get(f'0_{t_id}', 10.0)
        score = (window_width * 10.0) / (hp_req / 1000.0) + (task_tw_l[idx] * 2.0) + depot_dist
        task_scores.append((score, t_id))
    
    task_scores.sort() # Smallest score first
    
    # 4. Try to insert the best candidate task
    for _, t_id in task_scores:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_allowed_tugs = task_max_tugs[t_idx]
        
        # Find available tugboats and their current status
        tug_availability = []
        for k in range(num_tugs):
            route = solution.routes[k]
            last_node = route[-1] if route else -1
            
            # Calculate earliest possible arrival at t_id
            if last_node == -1:
                travel_dist = dist_matrix.get(f'0_{t_id}', 0)
                current_time = 0.0
            else:
                travel_dist = dist_matrix.get(f'{last_node}_{t_id}', 0)
                # Finish time of last task
                last_task_idx = last_node - 1
                last_start = solution.task_start_times[last_node]
                last_speed_idx = solution.task_service_speeds[last_node]
                last_service_time = task_dist[last_task_idx] / speed_values[last_speed_idx]
                current_time = last_start + last_service_time
            
            # Try different transit speeds (prefer fast to meet tight windows)
            for s_lvl in [2, 1, 0]:
                transit_time = travel_dist / speed_values[s_lvl]
                arrival_time = current_time + transit_time
                if arrival_time <= task_tw_u[t_idx]:
                    # This tugboat can reach the task
                    tug_availability.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k],
                        'transit_speed': s_lvl
                    })
                    break 

        # Try to form a team for the task
        # Sort by arrival time to minimize waiting, then by HP efficiency
        tug_availability.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        for num_tugs_to_use in range(1, max_allowed_tugs + 1):
            if num_tugs_to_use > len(tug_availability):
                continue
                
            # Pick the first 'num_tugs_to_use' tugboats
            selected_tugs = tug_availability[:num_tugs_to_use]
            total_hp = sum(t['hp'] for t in selected_tugs)
            
            if total_hp >= req_hp:
                # Potential match! Determine start time
                start_time = max(task_tw_l[t_idx], max(t['arrival'] for t in selected_tugs))
                
                if start_time <= task_tw_u[t_idx]:
                    # Choose service speed (prefer medium for fuel efficiency unless window is tight)
                    service_speed = 1
                    service_time = task_dist[t_idx] / speed_values[service_speed]
                    if start_time + service_time > problem_state['planning_horizon']:
                        service_speed = 2 # Speed up if hitting horizon
                    
                    # Construct Operator
                    from .operators import AppendTaskOperator
                    
                    return AppendTaskOperator(
                        tugboat_ids=[t['id'] for t in selected_tugs],
                        task_id=t_id,
                        start_time=start_time,
                        service_speed=service_speed,
                        transit_speeds_to=[t['transit_speed'] for t in selected_tugs],
                        transit_speeds_from=1 # Default medium to depot
                    ), algorithm_data

    return None, algorithm_data
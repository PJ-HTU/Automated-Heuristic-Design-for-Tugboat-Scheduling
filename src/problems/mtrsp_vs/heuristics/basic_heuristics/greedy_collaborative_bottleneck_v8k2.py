import math
import random
from typing import List, Dict, Union, Optional, Tuple

def greedy_collaborative_bottleneck_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #36.
    
    Characteristics of Instance #36:
    - High HP-demand tasks requiring collaborative tugboat assignments.
    - Tight time windows that overlap, creating scheduling bottlenecks.
    - Low CV indicates that standard greedy approaches fail to distinguish between 
      sub-optimal and optimal sequences.
    
    Strategy:
    1. Identify 'Bottleneck' tasks (High HP demand + narrow time window).
    2. Use a 'Virtual Lead Tug' logic to find the best start time and speed.
    3. Force collaborative assignment for HP-heavy tasks early in the construction.
    4. Optimize transit speeds to maximize slack for future insertions.
    """
    
    # Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    solution = problem_state['current_solution']
    
    # Identify solved and unsolved tasks
    solved_tasks = set(solution.task_start_times.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Rank unsolved tasks by 'Bottleneck Score'
    # Score = (Min HP Demand / Avg Tug HP) / (Time Window Width)
    avg_tug_hp = sum(problem_state['tugboat_horsepower']) / num_tugs
    
    task_scores = []
    for t_idx in unsolved_tasks:
        s = t_idx - 1
        hp_req = problem_state['task_min_horsepower'][s]
        tw_width = max(0.5, problem_state['task_time_window_upper'][s] - problem_state['task_time_window_lower'][s])
        # We prioritize tasks that are hard to satisfy (high HP) and have less flexibility
        score = (hp_req / avg_tug_hp) / tw_width
        task_scores.append((t_idx, score))
    
    # Sort by score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Try to insert the most challenging task
    for target_task, _ in task_scores:
        s_idx = target_task - 1
        hp_req = problem_state['task_min_horsepower'][s_idx]
        max_tugs_allowed = problem_state['task_max_tugs'][s_idx]
        
        # 2. Find candidate tugboats and their availability
        tugboat_candidates = []
        for k in range(num_tugs):
            route = solution.routes[k]
            last_node = route[-1] if route else -1
            
            # Current time at last node
            if last_node == -1:
                cur_time = 0.0
            else:
                s_prev = last_node - 1
                service_speed = solution.task_service_speeds[last_node]
                service_time = problem_state['task_service_distance'][s_prev] / problem_state['speed_values'][service_speed]
                cur_time = solution.task_start_times[last_node] + service_time
            
            # Min transit time to target task (at max speed)
            dist_key = f'0_{target_task}' if last_node == -1 else f'{last_node}_{target_task}'
            dist = problem_state['distance_matrix'].get(dist_key, 1000.0)
            min_transit = dist / problem_state['speed_values'][2]
            
            earliest_arrival = cur_time + min_transit
            if earliest_arrival <= problem_state['task_time_window_upper'][s_idx]:
                tugboat_candidates.append({
                    'id': k,
                    'earliest_arrival': earliest_arrival,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'last_node': last_node,
                    'dist': dist
                })
        
        # Sort tugboats by HP (descending) to satisfy requirement with fewer tugs
        tugboat_candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        # 3. Try to form a team for the task
        selected_tugs = []
        current_hp = 0.0
        latest_possible_arrival = 0.0
        
        for tug in tugboat_candidates:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            latest_possible_arrival = max(latest_possible_arrival, tug['earliest_arrival'])
            
            if current_hp >= hp_req and len(selected_tugs) <= max_tugs_allowed:
                # Potential match found
                start_time = max(latest_possible_arrival, problem_state['task_time_window_lower'][s_idx])
                
                # Verify fuel and time for all selected tugs
                # For simplicity in this heuristic, we pick medium service speed
                service_speed = 1 
                
                tug_ids = [t['id'] for t in selected_tugs]
                transit_speeds_to = []
                
                valid_team = True
                for t_data in selected_tugs:
                    # Calculate transit speed needed to hit start_time
                    needed_transit_time = start_time - (t_data['earliest_arrival'] - (t_data['dist'] / problem_state['speed_values'][2]))
                    if needed_transit_time <= 0:
                        transit_speed_idx = 2
                    else:
                        # Find slowest speed that makes it
                        transit_speed_idx = 0
                        for l in range(3):
                            if t_data['dist'] / problem_state['speed_values'][l] <= needed_transit_time:
                                transit_speed_idx = l
                                break
                        else:
                            valid_team = False; break
                    transit_speeds_to.append(transit_speed_idx)
                
                if valid_team:
                    # Success: Create the operator
                    from .mtrsp_vs_operators import AppendTaskOperator
                    
                    return AppendTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=target_task,
                        start_time=float(start_time),
                        service_speed=service_speed,
                        transit_speeds_to=transit_speeds_to,
                        transit_speeds_from=1 # Default medium for return to depot
                    ), algorithm_data
                
                # If not valid, continue trying to add more tugs if possible
            if len(selected_tugs) >= max_tugs_allowed:
                break

    # If no task can be appended, return None
    return None, algorithm_data
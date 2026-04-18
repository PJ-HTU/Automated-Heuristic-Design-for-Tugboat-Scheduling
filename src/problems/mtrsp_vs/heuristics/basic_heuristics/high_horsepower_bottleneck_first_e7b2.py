import math
import random
from typing import List, Dict, Union, Optional, Tuple

def high_horsepower_bottleneck_first_e7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #36.
    
    Observation: Instance #36 exhibits low differentiation, suggesting that the bottleneck 
    might be related to matching high-horsepower tugboats with high-demand tasks 
    within tight temporal clusters.
    
    Strategy: 
    1. Identify unexecuted tasks and sort them by a 'Criticality Index' 
       (Min HP Demand / Time Window Width).
    2. For the most critical task, identify the minimum set of tugboats that 
       satisfies the HP requirement while minimizing the 'Opportunity Cost' 
       (using a high-HP tug for a low-HP task).
    3. Optimize speed selection (service and transit) to just barely meet 
       the time window, preserving fuel for future assignments.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    solution = problem_state['current_solution']
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Prioritize tasks based on HP demand and Temporal Tightness
    # We look for tasks that are "hard" to satisfy
    task_priorities = []
    for tid in unsolved_tasks:
        idx = tid - 1
        tw_width = max(0.5, task_tw_u[idx] - task_tw_l[idx])
        # Criticality: High HP demand + Narrow Time Window
        criticality = task_min_hp[idx] / tw_width
        task_priorities.append((tid, criticality))
    
    # Sort tasks by criticality descending
    task_priorities.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Try to insert the most critical task
    for target_task, _ in task_priorities:
        t_idx = target_task - 1
        required_hp = task_min_hp[t_idx]
        max_allowed_tugs = task_max_tugs[t_idx]
        
        # Find available tugboats and their current status
        tugboat_candidates = []
        for k in range(num_tugs):
            route = solution.routes[k]
            last_node = route[-1] if route else -1 # -1 represents depot
            
            # Estimate earliest arrival at target_task
            if last_node == -1:
                d_prev_to_task = dist_matrix.get(f'0_{target_task}', 999.0)
                arrival_at_prev_exit = 0.0
            else:
                d_prev_to_task = dist_matrix.get(f'{last_node}_{target_task}', 999.0)
                # Calculate time when previous task ended
                prev_start = solution.task_start_times[last_node]
                prev_speed_idx = solution.task_service_speeds[last_node]
                prev_service_time = task_dist[last_node-1] / speed_vals[prev_speed_idx]
                arrival_at_prev_exit = prev_start + prev_service_time
            
            # Using medium speed (index 1) as baseline for feasibility check
            transit_time = d_prev_to_task / speed_vals[1]
            earliest_start = max(task_tw_l[t_idx], arrival_at_prev_exit + transit_time)
            
            if earliest_start <= task_tw_u[t_idx]:
                tugboat_candidates.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'earliest_start': earliest_start,
                    'dist': d_prev_to_task
                })
        
        # Sort tugboats: prefer those that result in early start but minimize HP waste
        # Heuristic: Sort by HP descending to satisfy the requirement with fewer tugs
        tugboat_candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        # Greedy selection of tugboats to meet HP
        selected_tugs = []
        current_hp_sum = 0
        latest_possible_start = task_tw_l[t_idx]
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp_sum += cand['hp']
            latest_possible_start = max(latest_possible_start, cand['earliest_start'])
            
            if current_hp_sum >= required_hp:
                break
        
        # Check if we successfully formed a valid group
        if current_hp_sum >= required_hp and len(selected_tugs) <= max_allowed_tugs:
            # Determine speeds
            # Service speed: try medium (1) first to save fuel, check horizon
            service_speed = 1
            service_time = task_dist[t_idx] / speed_vals[service_speed]
            if latest_possible_start + service_time > problem_state['planning_horizon']:
                service_speed = 2 # switch to fast
            
            # Transit speeds to task (all use same logic for the group)
            transit_speeds_to = []
            for k_id in selected_tugs:
                # Find the specific candidate to get the distance
                cand = next(c for c in tugboat_candidates if c['id'] == k_id)
                # If we are tight on time, use fast transit (2), else medium (1)
                if cand['earliest_start'] > task_tw_l[t_idx] + 0.5:
                    transit_speeds_to.append(2)
                else:
                    transit_speeds_to.append(1)
            
            # Create the operator
            from .operators import AppendTaskOperator
            operator = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=target_task,
                start_time=latest_possible_start,
                service_speed=service_speed,
                transit_speeds_to=transit_speeds_to,
                transit_speeds_from=1 # Default return to depot speed
            )
            
            # Update algorithm data to track this specialized logic
            algorithm_data['last_strategy'] = 'hp_bottleneck_append'
            algorithm_data['critical_task'] = target_task
            
            return operator, algorithm_data

    # fallback: if no task can be appended, return None
    return None, algorithm_data
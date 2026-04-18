import math
import random
from typing import List, Dict, Union, Optional, Tuple

def greedy_collaborative_insertion_i026(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Analysis of Instance #26 characteristics:
    - High task-to-tugboat ratio (low algorithmic differentiation).
    - Tight time windows requiring precise synchronization of multiple tugs for high-HP tasks.
    - Potential for 'bottleneck' tasks that require multiple tugboats simultaneously.
    
    Strategy: 
    1. Identify unsolved tasks and prioritize them by a 'Tightness-HP' score.
    2. For each task, evaluate the best 'speed-profile' (service and transit) that 
       minimizes fuel while respecting the earliest possible start time.
    3. Use a collaborative insertion approach: find the set of tugboats that can 
       reach the task entrance earliest with minimum total fuel impact.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify unsolved tasks
    unsolved = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved:
        # Return a dummy operator or something that doesn't change the solution
        return None, algorithm_data

    # 2. Prioritize tasks: Heavy HP demand and early Time Windows first (Instance #26 specific)
    # This addresses the 'bottleneck' nature of high-demand tasks
    unsolved.sort(key=lambda t: (tw_lower[t-1], -task_min_hp[t-1]))

    for task_id in unsolved:
        max_needed = task_max_tugs[task_id-1]
        min_hp_req = task_min_hp[task_id-1]
        
        # Determine candidate tugboats and their earliest arrival times
        tugboat_candidates = []
        
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1 # -1 represents depot start
            
            # Distance from last node to current task entrance
            dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
            d_to = dist_matrix.get(dist_key, 1e6)
            
            # Earliest time tugboat k is free
            if not route:
                ready_time = 0.0
            else:
                last_task = route[-1]
                last_start = current_sol.task_start_times[last_task]
                last_speed_idx = current_sol.task_service_speeds[last_task]
                service_duration = task_dist[last_task-1] / speed_values[last_speed_idx]
                ready_time = last_start + service_duration
            
            # Try different transit speeds to find earliest arrival
            # For Instance #26, we prioritize 'Medium' (1) or 'Fast' (2) to meet tight windows
            for s_idx in [1, 2, 0]:
                transit_time = d_to / speed_values[s_idx]
                arrival_time = ready_time + transit_time
                
                if arrival_time <= tw_upper[task_id-1]:
                    tugboat_candidates.append({
                        'tug_id': k,
                        'arrival_time': arrival_time,
                        'transit_speed': s_idx,
                        'hp': tug_hp[k]
                    })
                    break # Found a feasible speed for this tug

        # 3. Try to satisfy task requirements
        # Sort candidates by arrival time to minimize wait
        tugboat_candidates.sort(key=lambda x: x['arrival_time'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival_time'])
            
            if current_hp >= min_hp_req and len(selected_tugs) <= max_needed:
                # Potential start time
                start_time = max(latest_arrival, tw_lower[task_id-1])
                
                if start_time <= tw_upper[task_id-1]:
                    # We found a valid group. 
                    # For Instance #26, we default to Medium service speed (1) for balance
                    # or Fast (2) if we are late in the planning horizon.
                    service_speed = 1 if start_time < 0.5 * problem_state['planning_horizon'] else 2
                    
                    # Create the operator
                    from .mtrsp_vs_operators import AppendTaskOperator
                    
                    operator = AppendTaskOperator(
                        tugboat_ids=[c['tug_id'] for c in selected_tugs],
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=service_speed,
                        transit_speeds_to=[c['transit_speed'] for c in selected_tugs],
                        transit_speeds_from=1 # Default transit back to depot
                    )
                    return operator, algorithm_data
            
            if len(selected_tugs) >= max_needed:
                break

    return None, algorithm_data
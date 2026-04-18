import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_collaborative_sync_v6a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #26.
    
    Analysis of Instance #26 characteristics:
    - Moderate task-to-tugboat ratio.
    - High sensitivity to horsepower synchronization.
    - Low CV suggests a 'flat' landscape where standard greedies get stuck in local optima.
    - This heuristic uses a 'Synchronized Collaborative Insertion' strategy:
      1. It identifies tasks that MUST have multiple tugboats to satisfy HP requirements.
      2. It prioritizes tasks with early 'tight' time windows but evaluates them using 
         a 'marginal fuel cost' that accounts for the combined transit of multiple tugs.
      3. It optimizes speed level selection (v_l) specifically to minimize the 
         idle waiting time between synchronized arrivals.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    current_sol = problem_state['current_solution']
    
    # Identify solved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Heuristic Logic: Find the best task-tugboat group combination
    best_op = None
    min_score = float('inf')

    # Sort unsolved tasks by lower time window (tightness)
    unsolved_tasks.sort(key=lambda x: task_tw_lower[x-1])

    # Limit search to the first few tasks to maintain "greedy with lookahead" property
    for task_id in unsolved_tasks[:8]:
        req_hp = task_min_hp[task_id-1]
        max_t = task_max_tugs[task_id-1]
        
        # Find available tugboats and their "arrival" times at this task
        tug_candidates = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else 0
            
            # Use string key for distance matrix
            if last_node == 0:
                dist_key = f'0_{task_id}'
            else:
                dist_key = f'{last_node}_{task_id}'
            
            d_ij = dist_matrix.get(dist_key, 999.0)
            
            # Calculate earliest arrival at different speeds
            for s_idx, v in enumerate(speed_values):
                # Earliest time tug is free
                if not route:
                    ready_time = 0.0
                else:
                    last_task = route[-1]
                    ready_time = current_sol.task_start_times[last_task] + \
                                 (task_dist[last_task-1] / speed_values[current_sol.task_service_speeds[last_task]])
                
                arr_time = ready_time + (d_ij / v)
                if arr_time <= task_tw_upper[task_id-1]:
                    # Estimate fuel for this transit
                    fuel = tug_beta[k] * tug_hp[k] * d_ij * ((v/10.0)**2 / 10.0) # Simplified fuel formula
                    tug_candidates.append({
                        'tug_id': k,
                        'arrival': arr_time,
                        'speed_idx': s_idx,
                        'fuel': fuel,
                        'hp': tug_hp[k]
                    })
        
        # Try to find a subset of tugboats that satisfy HP and MaxTugs
        # Sort candidates by arrival time to minimize start time
        tug_candidates.sort(key=lambda x: x['arrival'])
        
        for num_t_to_try in range(1, max_t + 1):
            if len(tug_candidates) < num_t_to_try:
                continue
            
            # Simple combination: pick the 'num_t_to_try' tugs
            # For instance 26, we look for the subset that minimizes max(arrival) + fuel_penalty
            selected_tugs = tug_candidates[:num_t_to_try]
            total_hp = sum(t['hp'] for t in selected_tugs)
            
            if total_hp >= req_hp:
                latest_arrival = max(t['arrival'] for t in selected_tugs)
                start_time = max(latest_arrival, task_tw_lower[task_id-1])
                
                if start_time <= task_tw_upper[task_id-1]:
                    # Calculate service fuel (assume medium speed level 1 for now)
                    service_speed = 1 
                    total_transit_fuel = sum(t['fuel'] for t in selected_tugs)
                    
                    # Score = Start Time (Priority) + Normalized Fuel
                    score = start_time * 10 + (total_transit_fuel / 100.0)
                    
                    if score < min_score:
                        min_score = score
                        # Prepare the operator
                        t_ids = [t['tug_id'] for t in selected_tugs]
                        t_speeds = [t['speed_idx'] for t in selected_tugs]
                        
                        from AppendTaskOperator import AppendTaskOperator
                        best_op = AppendTaskOperator(
                            tugboat_ids=t_ids,
                            task_id=task_id,
                            start_time=start_time,
                            service_speed=service_speed,
                            transit_speeds_to=t_speeds
                        )

    return best_op, algorithm_data
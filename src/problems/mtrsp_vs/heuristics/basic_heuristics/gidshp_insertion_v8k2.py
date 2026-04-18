import math
from typing import List, Dict, Tuple, Union, Optional

def gidshp_insertion_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Greedy Insertion with Dynamic Speed and HP-Tightness.
    Specialized for instances where tasks have diverse HP demands and tight time windows.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    solution = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Priority Scoring: HP Demand / Max Tug HP + Time Window Urgency
    max_tug_hp = max(tug_hp)
    task_priorities = []
    for t_id in unsolved_tasks:
        idx = t_id - 1
        hp_tightness = task_min_hp[idx] / max_tug_hp
        tw_urgency = 1.0 / (tw_upper[idx] - tw_lower[idx] + 0.1)
        # Weighting tightness more for instance differentiation
        score = (hp_tightness * 0.7) + (tw_urgency * 0.3)
        task_priorities.append((score, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Try to insert the highest priority task
    for _, task_id in task_priorities:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_allowed_tugs = task_max_tugs[idx]
        
        # Find feasible tugboat combinations
        # We look for the best single tugboat or best pair
        potential_tug_groups = []
        for k in range(num_tugs):
            if tug_hp[k] >= req_hp:
                potential_tug_groups.append([k])
        
        if max_allowed_tugs > 1:
            for k1 in range(num_tugs):
                for k2 in range(k1 + 1, num_tugs):
                    if tug_hp[k1] + tug_hp[k2] >= req_hp:
                        potential_tug_groups.append([k1, k2])

        # Evaluate each group
        for tugs in potential_tug_groups:
            # Try different speed levels (0=slow, 1=med, 2=fast)
            for s_speed in [0, 1, 2]:
                service_time = task_dist[idx] / speed_vals[s_speed]
                
                # Determine possible start time (earliest feasible)
                earliest_start = tw_lower[idx]
                latest_start = tw_upper[idx]
                
                # Check arrival times for all tugs in group
                can_reach = True
                transit_speeds = []
                
                for k in tugs:
                    route = solution.routes[k]
                    last_node = route[-1] if route else -1
                    dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
                    d_transit = dist_matrix.get(dist_key, 9999.0)
                    
                    # Calculate arrival time from last node
                    if last_node == -1:
                        prev_finish_time = 0
                    else:
                        prev_task_idx = last_node - 1
                        prev_s_speed = solution.task_service_speeds[last_node]
                        prev_finish_time = solution.task_start_times[last_node] + (task_dist[prev_task_idx] / speed_vals[prev_s_speed])
                    
                    # Try to find a transit speed that works
                    found_transit = False
                    for t_speed in [0, 1, 2]:
                        arr_time = prev_finish_time + (d_transit / speed_vals[t_speed])
                        if arr_time <= latest_start:
                            earliest_start = max(earliest_start, arr_time)
                            transit_speeds.append(t_speed)
                            found_transit = True
                            break # Found slowest (cheapest) transit speed
                    
                    if not found_transit:
                        can_reach = False
                        break
                
                if can_reach and earliest_start <= latest_start:
                    # Check fuel (simplified check)
                    # Create the operator
                    from .operators import AppendTaskOperator
                    op = AppendTaskOperator(
                        tugboat_ids=tugs,
                        task_id=task_id,
                        start_time=earliest_start,
                        service_speed=s_speed,
                        transit_speeds_to=transit_speeds,
                        transit_speeds_from=1 # Default medium for return
                    )
                    return op, algorithm_data

    return None, algorithm_data
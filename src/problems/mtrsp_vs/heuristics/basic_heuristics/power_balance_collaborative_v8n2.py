import math
from typing import List, Dict, Tuple, Union, Optional

def power_balance_collaborative_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on horsepower-heavy task allocation and fuel-efficient speed selection.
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
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify Unsolved Tasks and sort by a combination of HP demand and TW urgency
    unsolved = []
    for i in range(1, num_tasks + 1):
        if i not in solved_tasks:
            # Priority score: Higher for earlier deadlines and higher HP needs
            urgency = 1.0 / (task_tw_upper[i-1] + 1.0)
            hp_weight = task_min_hp[i-1] / max(task_min_hp)
            priority = urgency * 0.7 + hp_weight * 0.3
            unsolved.append((priority, i))
    
    unsolved.sort(key=lambda x: x[0], reverse=True)
    
    if not unsolved:
        return None, algorithm_data

    # 3. Try to insert the highest priority task
    for _, task_id in unsolved:
        # Determine how many tugs and which ones
        # Sort tugboats by current availability (end time)
        tug_availability = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            if not route:
                curr_time = 0.0
                curr_node = 0 # Depot
            else:
                last_task = route[-1]
                curr_time = current_sol.task_start_times[last_task]
                # Service time at last task
                s_speed = current_sol.task_service_speeds[last_task]
                curr_time += task_dist[last_task-1] / speed_values[s_speed]
                curr_node = last_task
            tug_availability.append((curr_time, curr_node, k))
        
        # Filter tugboats that can reach the task within time window
        possible_tugs = []
        for avail_time, last_node, k in tug_availability:
            # Distance from last_node to task entrance
            dist_key = f"{last_node}_{task_id}" if last_node != 0 else f"0_{task_id}"
            d_to = dist_matrix.get(dist_key, 1000.0)
            
            # Check if reachable at max speed
            min_transit_time = d_to / speed_values[2]
            if avail_time + min_transit_time <= task_tw_upper[task_id-1]:
                possible_tugs.append({
                    'id': k,
                    'arrival_earliest': avail_time + min_transit_time,
                    'dist': d_to,
                    'hp': tug_hp[k]
                })
        
        if not possible_tugs:
            continue
            
        # Try to find a combination of tugs to satisfy HP requirement
        possible_tugs.sort(key=lambda x: x['arrival_earliest'])
        
        selected_tugs = []
        current_hp = 0.0
        max_allowed = task_max_tugs[task_id-1]
        
        for p_tug in possible_tugs:
            selected_tugs.append(p_tug['id'])
            current_hp += p_tug['hp']
            if current_hp >= task_min_hp[task_id-1] or len(selected_tugs) >= max_allowed:
                break
        
        if current_hp >= task_min_hp[task_id-1] and len(selected_tugs) <= max_allowed:
            # Determine start time (latest of arrivals and window lower bound)
            latest_arrival = 0.0
            transit_speeds = []
            for tid in selected_tugs:
                # Find the specific arrival for this tug
                t_info = next(item for item in possible_tugs if item['id'] == tid)
                # Optimize transit speed: use slowest possible to save fuel
                chosen_v = 2 # Default fast
                for v_idx in [0, 1, 2]:
                    travel_time = t_info['dist'] / speed_values[v_idx]
                    # Find arrival time if this speed used
                    # Re-get avail_time for this specific tug
                    orig_avail = next(a[0] for a in tug_availability if a[2] == tid)
                    if orig_avail + travel_time <= task_tw_upper[task_id-1]:
                        chosen_v = v_idx
                        break
                
                transit_speeds.append(chosen_v)
                orig_avail = next(a[0] for a in tug_availability if a[2] == tid)
                latest_arrival = max(latest_arrival, orig_avail + (t_info['dist'] / speed_values[chosen_v]))
            
            start_time = max(latest_arrival, task_tw_lower[task_id-1])
            
            # Final validation of start_time
            if start_time <= task_tw_upper[task_id-1]:
                # Service speed selection: prefer medium (1) for balance
                service_speed = 1
                
                # Use AppendTaskOperator
                from .operators import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=start_time,
                    service_speed=service_speed,
                    transit_speeds_to=transit_speeds,
                    transit_speeds_from=1 # Default medium to return
                )
                return op, algorithm_data

    return None, algorithm_data
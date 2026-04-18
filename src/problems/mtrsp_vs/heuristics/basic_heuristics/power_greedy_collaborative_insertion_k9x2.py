import math
from typing import List, Dict, Tuple, Union, Optional

def power_greedy_collaborative_insertion_k9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Characteristics of Instance #26:
    - Low performance variance among existing heuristics suggests a 'plateau' in the search space.
    - Requires precise coordination of tugboat horsepower to meet H^min_s without over-committing.
    - Benefit from 'Power-Packing': selecting the smallest combination of tugboats that 
      satisfies the HP requirement to keep larger tugboats free for high-demand tasks.
    - Uses a greedy insertion with a look-ahead on temporal slack.
    """
    
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify unserved tasks
    served_tasks = set(sol.task_tugboats.keys())
    unserved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Sort tasks by a combination of tightness and horsepower demand
    # Instance 26 benefits from solving high-HP, early-window tasks first
    def task_priority(tid):
        idx = tid - 1
        return problem_state['task_time_window_lower'][idx] * 0.7 + \
               (1.0 / (problem_state['task_min_horsepower'][idx] + 1)) * 0.3

    unserved_tasks.sort(key=task_priority)

    # 3. Pre-calculate tugboat availability
    tug_end_times = [0.0] * num_tugs
    tug_end_nodes = [-1] * num_tugs # -1 represents depot 0
    
    for k in range(num_tugs):
        route = sol.routes[k]
        if route:
            last_task = route[-1]
            # Calculate when this tug finishes the last task
            start_t = sol.task_start_times[last_task]
            speed_idx = sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][speed_idx]
            tug_end_times[k] = start_t + service_time
            tug_end_nodes[k] = last_task

    # 4. Try to insert the best unserved task
    for task_id in unserved_tasks:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        d_s = problem_state['task_service_distance'][idx]

        # Find candidate tugboats (those that can reach the task within time window)
        candidates = []
        for k in range(num_tugs):
            # Try transit speed 'fast' (index 2) to check reachability
            dist_key = f"{tug_end_nodes[k] if tug_end_nodes[k] != -1 else 0}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 9999.0)
            transit_time = dist / problem_state['speed_values'][2]
            earliest_arrival = tug_end_times[k] + transit_time
            
            if earliest_arrival <= b_s:
                # Calculate fuel efficiency or HP contribution
                candidates.append({
                    'id': k,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'arrival': earliest_arrival,
                    'dist': dist
                })

        # Sort candidates by Horsepower (Ascending) to implement "Power-Packing"
        # We want to use the smallest tugboats that satisfy the requirement
        candidates.sort(key=lambda x: x['hp'])

        # Try to find a subset of tugboats
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= min_hp:
                break
        
        if current_hp >= min_hp and len(selected_tugs) <= max_tugs:
            # Valid group found. Determine start time and speeds.
            # Start at max(earliest_arrival, a_s)
            start_time = max(latest_arrival, a_s)
            
            # Use medium speed for service as a baseline for fuel efficiency
            service_speed = 1 
            
            # Determine transit speeds to the task
            transit_speeds_to = []
            for k_id in selected_tugs:
                dist_key = f"{tug_end_nodes[k_id] if tug_end_nodes[k_id] != -1 else 0}_{task_id}"
                dist = problem_state['distance_matrix'].get(dist_key, 0.0)
                # Select slowest speed that still makes the start_time
                best_v = 2
                for v_idx in [0, 1, 2]:
                    v = problem_state['speed_values'][v_idx]
                    if tug_end_times[k_id] + (dist/v) <= start_time + 1e-6:
                        best_v = v_idx
                        break
                transit_speeds_to.append(best_v)

            from .operators import AppendTaskOperator
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=start_time,
                service_speed=service_speed,
                transit_speeds_to=transit_speeds_to,
                transit_speeds_from=1 # Default medium
            )
            return op, algorithm_data

    return None, algorithm_data
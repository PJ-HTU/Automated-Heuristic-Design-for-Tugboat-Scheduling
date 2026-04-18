import math
from typing import List, Dict, Tuple, Union, Optional

def regret_based_multi_tug_greedy_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #6 focusing on regret-based task selection
    and optimized multi-tugboat assignment.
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
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    current_sol = problem_state['current_solution']
    
    # Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        # Return a dummy operation if all tasks are solved
        return None, algorithm_data

    # 2. Heuristic Logic: Find the best task to insert
    # We calculate a "potential" for each task based on HP requirement and TW tightness
    task_scores = []
    for tid in unsolved_tasks:
        idx = tid - 1
        # Difficulty = HP demand * (1 / Time Window Width)
        tw_width = max(0.1, task_tw_u[idx] - task_tw_l[idx])
        difficulty = task_min_hp[idx] / tw_width
        task_scores.append((difficulty, tid))
    
    # Sort tasks by difficulty descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    for _, tid in task_scores:
        idx = tid - 1
        max_needed = task_max_tugs[idx]
        min_hp_req = task_min_hp[idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Calculate earliest arrival at task tid for tug k
            # Try different transit speeds
            for s_lvl in range(3):
                v_transit = speed_values[s_lvl]
                key = f"0_{tid}" if last_node == -1 else f"{last_node}_{tid}"
                d_transit = dist_matrix.get(key, 1000.0)
                t_transit = d_transit / v_transit
                
                # Arrival time
                if last_node == -1:
                    arrival_time = t_transit
                else:
                    # Current end time of tug k
                    # This is a simplification; in a real scenario we'd track time per tug
                    prev_tid = last_node
                    prev_start = current_sol.task_start_times[prev_tid]
                    prev_speed = current_sol.task_service_speeds[prev_tid]
                    prev_dist = task_dist[prev_tid - 1]
                    prev_service_time = prev_dist / speed_values[prev_speed]
                    arrival_time = prev_start + prev_service_time + t_transit
                
                if arrival_time <= task_tw_u[idx]:
                    candidates.append({
                        'tug_id': k,
                        'arrival': arrival_time,
                        'transit_speed': s_lvl,
                        'hp': tug_hp[k]
                    })
                    break # Found a valid speed for this tug
        
        # Try to satisfy HP requirement with available candidates
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_needed:
                break
        
        if current_hp >= min_hp_req:
            # We found a valid group!
            start_time = max(latest_arrival, task_tw_l[idx])
            
            # Choose service speed (prefer medium for fuel/time balance)
            service_speed = 1 
            
            # Construct Operator
            from .operators import AppendTaskOperator
            
            tug_ids = [c['tug_id'] for c in selected_tugs]
            transit_to = [c['transit_speed'] for c in selected_tugs]
            
            # Default transit back to depot at medium speed
            transit_from = [1] * len(tug_ids)
            
            op = AppendTaskOperator(
                tugboat_ids=tug_ids,
                task_id=tid,
                start_time=start_time,
                service_speed=service_speed,
                transit_speeds_to=transit_to,
                transit_speeds_from=transit_from
            )
            return op, algorithm_data

    return None, algorithm_data
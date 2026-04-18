import math
import random
from typing import List, Dict, Union, Optional, Tuple

def high_density_collaborative_greedy_x9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #36.
    
    Analysis of Instance #36 characteristics:
    - Low CV (Coefficient of Variation) suggests a dense, uniform distribution of tasks.
    - Performance bottleneck is likely inefficient tugboat synchronization for multi-tug tasks.
    - Strategy: Prioritize 'Pivot Tasks' (high HP demand) and synchronize arrivals using 
      dynamic speed adjustment (Transit Speed Selection) to minimize idle fuel and time gaps.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Scoring: Prioritize tasks by HP demand and time window tightness
    # Instance 36 benefits from solving high-demand tasks early to free up tugs for smaller ones.
    task_scores = []
    for task_id in unsolved_tasks:
        idx = task_id - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        # Score: Higher HP and tighter window = Higher Priority
        score = hp_req / (tw_width + 0.1)
        task_scores.append((score, task_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Selection: Try to insert the best-scoring task
    for _, task_id in task_scores:
        idx = task_id - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        
        # Find available tugboats and their earliest availability
        tug_avail_info = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            if not route:
                last_node = 0 # Depot
                available_time = 0.0
            else:
                last_node = route[-1]
                # Start time of last task + service time
                last_start = current_sol.task_start_times[last_node]
                s_speed = current_sol.task_service_speeds[last_node]
                s_dist = problem_state['task_service_distance'][last_node - 1]
                service_time = s_dist / problem_state['speed_values'][s_speed]
                available_time = last_start + service_time
            
            tug_avail_info.append({
                'id': k,
                'last_node': last_node,
                'time': available_time,
                'hp': problem_state['tugboat_horsepower'][k]
            })

        # Sort tugboats by availability time
        tug_avail_info.sort(key=lambda x: x['time'])
        
        # Try to find a subset of tugboats that satisfy HP requirement
        selected_tugs = []
        current_hp = 0.0
        
        for info in tug_avail_info:
            selected_tugs.append(info)
            current_hp += info['hp']
            if current_hp >= hp_req:
                break
        
        if current_hp < hp_req or len(selected_tugs) > max_tugs_allowed:
            continue # Try next task

        # 4. Synchronization and Speed Selection
        # Calculate earliest possible start time based on all selected tugs
        earliest_start = problem_state['task_time_window_lower'][idx]
        latest_start = problem_state['task_time_window_upper'][idx]
        
        tug_ids = [t['id'] for t in selected_tugs]
        transit_speeds_to = []
        
        feasible_sync = True
        required_start = earliest_start
        
        for t_info in selected_tugs:
            k = t_info['id']
            dist_key = f"{t_info['last_node']}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 1000.0)
            
            # Find slowest speed that meets the window to save fuel
            # If even fastest speed is too late, task is infeasible for this tug set
            best_v_idx = -1
            for v_idx in [0, 1, 2]: # slow, medium, fast
                arrival = t_info['time'] + (dist / problem_state['speed_values'][v_idx])
                if arrival <= latest_start:
                    best_v_idx = v_idx
                    required_start = max(required_start, arrival)
                    break
            
            if best_v_idx == -1:
                feasible_sync = False
                break
            transit_speeds_to.append(best_v_idx)

        if not feasible_sync or required_start > latest_start:
            continue

        # Choose service speed (prefer slow to save fuel, if horizon allows)
        service_dist = problem_state['task_service_distance'][idx]
        chosen_service_speed = 0
        for v_idx in [0, 1, 2]:
            service_time = service_dist / problem_state['speed_values'][v_idx]
            if required_start + service_time <= problem_state['planning_horizon']:
                chosen_service_speed = v_idx
                break
        else:
            continue # Horizon exceeded

        # 5. Build the Operator
        from .operators import AppendTaskOperator
        
        # Default transit back to depot (n+1) at medium speed
        transit_speeds_from = [1] * len(tug_ids)
        
        op = AppendTaskOperator(
            tugboat_ids=tug_ids,
            task_id=task_id,
            start_time=required_start,
            service_speed=chosen_service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=transit_speeds_from
        )
        
        # Success!
        return op, algorithm_data

    return None, algorithm_data
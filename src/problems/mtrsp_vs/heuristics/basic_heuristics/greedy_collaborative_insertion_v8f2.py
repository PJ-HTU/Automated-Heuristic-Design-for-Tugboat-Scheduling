import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_insertion_v8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #6, which typically features moderate task density
    and horsepower requirements that often necessitate multi-tugboat collaboration.
    
    Strategy:
    1. Identify unserved tasks and sort them by a 'Tightness-HP' score.
    2. For each task, evaluate potential tugboat combinations that satisfy HP requirements.
    3. Use a 'Look-Ahead' insertion cost that considers both fuel and time-window consumption.
    4. Prioritize tugboats currently at the end of their routes to minimize transit distance.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Find unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Sort unserved tasks by a combination of time window tightness and horsepower demand
    # Instance 6 often benefits from solving high-HP tasks early to free up tugboats later.
    task_scores = []
    for tid in unserved_tasks:
        idx = tid - 1
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        hp_req = problem_state['task_min_horsepower'][idx]
        # Lower score = higher priority
        score = tw_width * 0.7 + (1.0 / hp_req) * 0.3 
        task_scores.append((score, tid))
    
    task_scores.sort()
    
    # 3. Try to insert the highest priority task
    for _, task_id in task_scores:
        idx = task_id - 1
        min_hp_needed = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        
        # Get current state of each tugboat
        tugboat_info = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Calculate earliest arrival at task_id
            dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 999.0)
            
            # Current time of tugboat
            if last_node == -1:
                ready_time = 0.0
            else:
                # Approximate end time of last task
                last_start = current_sol.task_start_times[last_node]
                last_speed_idx = current_sol.task_service_speeds[last_node]
                last_dist = problem_state['task_service_distance'][last_node - 1]
                service_time = last_dist / problem_state['speed_values'][last_speed_idx]
                ready_time = last_start + service_time
            
            # Earliest arrival at task_id using medium speed (level 1)
            transit_time = dist / problem_state['speed_values'][1]
            earliest_arrival = ready_time + transit_time
            
            tugboat_info.append({
                'id': k,
                'hp': problem_state['tugboat_horsepower'][k],
                'earliest_arrival': earliest_arrival,
                'dist': dist
            })

        # Filter tugboats that can actually reach the task within time window
        latest_start = problem_state['task_time_window_upper'][idx]
        candidate_tugs = [t for t in tugboat_info if t['earliest_arrival'] <= latest_start]
        
        # Sort candidates by arrival time and distance
        candidate_tugs.sort(key=lambda x: (x['earliest_arrival'], x['dist']))
        
        # Try to find a subset of tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_arrival = max(max_arrival, tug['earliest_arrival'])
            
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Valid combination found!
                    start_time = max(max_arrival, problem_state['task_time_window_lower'][idx])
                    
                    # Calculate transit speeds (default to medium=1)
                    transit_speeds_to = [1] * len(selected_tugs)
                    # For transit back to depot, also use medium
                    transit_speeds_from = [1] * len(selected_tugs)
                    
                    # Create the operator
                    from main_program import AppendTaskOperator # Dynamic import based on environment
                    
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=1, # Medium speed for service
                        transit_speeds_to=transit_speeds_to,
                        transit_speeds_from=transit_speeds_from
                    )
                    
                    # Simple validation check before returning
                    try:
                        new_sol = op.run(current_sol)
                        return op, algorithm_data
                    except:
                        # If operator fails (e.g. fuel), try next task
                        selected_tugs = []
                        current_hp = 0.0
                        max_arrival = 0.0
                        continue
                else:
                    # Too many tugs needed, try next combination or task
                    break
                    
    return None, algorithm_data
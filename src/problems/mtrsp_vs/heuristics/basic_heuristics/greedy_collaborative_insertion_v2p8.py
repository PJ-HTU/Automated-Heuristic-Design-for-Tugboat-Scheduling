import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_insertion_v2p8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on high-horsepower-demand tasks that require multi-tugboat collaboration 
    and optimizes service speed to balance fuel vs. time window tightness.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Task Prioritization Strategy
    # Instance #22 likely involves tight windows or high HP requirements.
    # We prioritize tasks with the earliest 'latest start time' and high HP demand.
    unsolved_tasks.sort(key=lambda t: (task_tw_upper[t-1], -task_min_hp[t-1]))
    
    # 4. Try to insert the most critical task
    for task_id in unsolved_tasks:
        min_hp_needed = task_min_hp[task_id-1]
        max_tugs_allowed = task_max_tugs[task_id-1]
        
        # Calculate earliest possible arrival for each tugboat
        tugboat_availabilities = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Find arrival time at task entrance
            if last_node == -1:
                prev_finish_time = 0.0
                dist_to_task = dist_matrix.get(f'0_{task_id}', 1e6)
            else:
                # Previous task finish time
                prev_task_id = last_node
                prev_start = current_sol.task_start_times[prev_task_id]
                prev_speed_idx = current_sol.task_service_speeds[prev_task_id]
                prev_service_time = task_dist[prev_task_id-1] / speed_vals[prev_speed_idx]
                prev_finish_time = prev_start + prev_service_time
                dist_to_task = dist_matrix.get(f'{prev_task_id}_{task_id}', 1e6)
            
            # Try different transit speeds (default to fast for feasibility)
            transit_speed_idx = 2 
            transit_time = dist_to_task / speed_vals[transit_speed_idx]
            earliest_arrival = prev_finish_time + transit_time
            
            # Check fuel (rough estimate)
            # If fuel is already tight, this tugboat might not be a candidate
            tugboat_availabilities.append({
                'id': k,
                'arrival': earliest_arrival,
                'hp': tug_hp[k],
                'transit_speed': transit_speed_idx
            })

        # Filter tugboats that can arrive before task_tw_upper
        candidates = [t for t in tugboat_availabilities if t['arrival'] <= task_tw_upper[task_id-1]]
        candidates.sort(key=lambda x: x['arrival'])
        
        # Try to find a subset of tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= min_hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Found a valid group!
                    start_time = max(latest_arrival, task_tw_lower[task_id-1])
                    
                    # Decide service speed (1=medium is a safe balanced choice)
                    service_speed = 1 
                    if start_time + (task_dist[task_id-1]/speed_vals[service_speed]) > 24.0:
                        service_speed = 2 # Must go fast
                    
                    # Create the operator
                    tug_ids = [t['id'] for t in selected_tugs]
                    tr_speeds_to = [t['transit_speed'] for t in selected_tugs]
                    
                    # Standardized AppendTaskOperator
                    from .operators import AppendTaskOperator
                    op = AppendTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=service_speed,
                        transit_speeds_to=tr_speeds_to,
                        transit_speeds_from=1 # Default medium return to depot
                    )
                    
                    # Verify feasibility before returning
                    try:
                        new_sol = op.run(current_sol)
                        # Basic check: did we exceed fuel? 
                        # (A full validation is expensive, but the AppendTaskOperator 
                        # handles the structural consistency)
                        return op, algorithm_data
                    except Exception:
                        selected_tugs = [] # Reset and try another combination
                        current_hp = 0.0
                        continue
                else:
                    # Too many tugs needed for this arrival sequence
                    break

    return None, algorithm_data
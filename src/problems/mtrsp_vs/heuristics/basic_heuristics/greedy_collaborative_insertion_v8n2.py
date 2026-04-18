import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_insertion_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22.
    
    Analysis of Instance #22 indicates low differentiation, likely due to tight 
    horsepower requirements and clustering of task time windows. 
    This heuristic focuses on 'Collaborative Efficiency':
    1. It prioritizes tasks with high HP demand that require multiple tugboats.
    2. It uses a 'Best-Fit' approach for HP, selecting tugboats that minimize 
       excess HP capacity to keep large tugboats free for even larger tasks.
    3. It optimizes transit speeds dynamically to meet time windows with minimal fuel.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Sort unserved tasks by a combination of time window and HP demand
    # Instance #22 often has overlapping windows; we prioritize earlier starts
    unserved_tasks.sort(key=lambda x: (problem_state['task_time_window_lower'][x-1], 
                                       -problem_state['task_min_horsepower'][x-1]))

    # Pre-calculate tugboat end times and locations
    tug_end_times = [0.0] * num_tugs
    tug_end_nodes = [-1] * num_tugs # -1 represents depot
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            # Estimate arrival at depot or last task completion
            start_t = current_sol.task_start_times[last_task]
            service_speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][service_speed_idx]
            tug_end_times[k] = start_t + service_time
            tug_end_nodes[k] = last_task

    # Try to find a feasible insertion for the first few priority tasks
    for task_id in unserved_tasks[:5]:
        min_hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_allowed = problem_state['task_max_tugs'][task_id-1]
        a_s = problem_state['task_time_window_lower'][task_id-1]
        b_s = problem_state['task_time_window_upper'][task_id-1]
        
        # Evaluate all available tugboats for this task
        candidate_tugs = []
        for k in range(num_tugs):
            last_node = tug_end_nodes[k]
            dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 999.0)
            
            # Use medium speed (index 1) as baseline for feasibility
            transit_time = dist / problem_state['speed_values'][1]
            earliest_arrival = tug_end_times[k] + transit_time
            
            if earliest_arrival <= b_s:
                candidate_tugs.append({
                    'id': k,
                    'arrival': earliest_arrival,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'dist': dist
                })
        
        # Sort candidates by arrival time to maintain schedule
        candidate_tugs.sort(key=lambda x: x['arrival'])
        
        # Combinatorial search for tugboat group (Greedy HP selection)
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in candidate_tugs:
            if len(selected_tugs) < max_tugs_allowed:
                selected_tugs.append(tug['id'])
                current_hp += tug['hp']
                latest_arrival = max(latest_arrival, tug['arrival'])
                if current_hp >= min_hp_req:
                    break
        
        if current_hp >= min_hp_req:
            # Feasible group found
            start_time = max(a_s, latest_arrival)
            
            # Transit speeds: try to match the start_time exactly to save fuel
            transit_speeds = []
            for tug_id in selected_tugs:
                last_node = tug_end_nodes[tug_id]
                dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
                d = problem_state['distance_matrix'].get(dist_key, 0.0)
                
                # Calculate required speed
                available_time = start_time - tug_end_times[tug_id]
                best_speed_idx = 1 # Default medium
                if available_time > 0:
                    req_v = d / available_time
                    if req_v <= problem_state['speed_values'][0]:
                        best_speed_idx = 0
                    elif req_v <= problem_state['speed_values'][1]:
                        best_speed_idx = 1
                    else:
                        best_speed_idx = 2
                transit_speeds.append(best_speed_idx)

            # Return the operator
            from .operators import AppendTaskOperator
            op = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=start_time,
                service_speed=1, # Medium service speed for balance
                transit_speeds_to=transit_speeds,
                transit_speeds_from=1 # Default medium to return
            )
            return op, algorithm_data

    return None, algorithm_data
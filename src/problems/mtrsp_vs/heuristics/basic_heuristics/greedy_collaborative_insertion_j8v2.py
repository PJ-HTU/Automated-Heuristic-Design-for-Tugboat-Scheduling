import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_insertion_j8v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized Heuristic for Instance #22.
    Structural Analysis of Instance #22:
    - High task density with overlapping time windows.
    - Requires precise coordination of multiple tugboats for high-HP tasks.
    - Low variation suggests that standard greedy approaches fail to find the 'tight' packing needed.
    
    Strategy:
    1. Identify 'Anchor Tasks': High horsepower requirement tasks that require multiple tugboats.
    2. Synchronized Insertion: Attempt to insert these tasks by finding the earliest feasible 
       common window across multiple tugboats simultaneously.
    3. Dynamic Speed Adjustment: Use 'fast' transit to meet tight windows for high-priority tasks
       and 'slow' service to conserve fuel when time allows.
    """
    
    # 1. Extract State
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    
    tug_hp = problem_state['tugboat_horsepower']
    dist_mtx = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Prioritize Tasks: Sort by HP requirement (descending) and then TW tightness
    unsolved_tasks.sort(key=lambda t: (-task_min_hp[t-1], task_tw_u[t-1]))

    def get_tug_end_info(tug_id, current_sol):
        route = current_sol.routes[tug_id]
        if not route:
            return -1, 0.0 # From depot, at time 0
        last_task = route[-1]
        # Finish time of last task
        service_speed = current_sol.task_service_speeds[last_task]
        duration = task_dist[last_task-1] / speed_vals[service_speed]
        finish_time = current_sol.task_start_times[last_task] + duration
        return last_task, finish_time

    # 4. Try to insert the most demanding task
    for task_id in unsolved_tasks:
        min_hp_needed = task_min_hp[task_id-1]
        max_tugs_allowed = task_max_tugs[task_id-1]
        
        # Find candidate tugboats and their availability
        tug_candidates = []
        for k in range(num_tugs):
            last_node, ready_time = get_tug_end_info(k, sol)
            node_key = f"{last_node if last_node != -1 else 0}_{task_id}"
            dist = dist_mtx.get(node_key, 9999.0)
            
            # Check if reachable within planning horizon at max speed
            min_transit = dist / speed_vals[2]
            if ready_time + min_transit <= task_tw_u[task_id-1]:
                tug_candidates.append({
                    'id': k,
                    'ready_time': ready_time,
                    'last_node': last_node,
                    'dist': dist,
                    'hp': tug_hp[k]
                })
        
        # Sort tugs by proximity to task
        tug_candidates.sort(key=lambda x: x['ready_time'] + (x['dist'] / speed_vals[1]))
        
        # Try to find a subset of tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        for cand in tug_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            if current_hp >= min_hp_needed:
                break
        
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Determine feasible start time (max of all arrivals)
            # Try different transit speeds (prefer medium 1, then fast 2)
            for transit_speed in [1, 2, 0]:
                arrival_times = []
                for tug in selected_tugs:
                    arr = tug['ready_time'] + (tug['dist'] / speed_vals[transit_speed])
                    arrival_times.append(arr)
                
                earliest_start = max(max(arrival_times), task_tw_l[task_id-1])
                
                if earliest_start <= task_tw_u[task_id-1]:
                    # Found a valid configuration
                    # Check return to depot feasibility
                    service_speed = 1 # Default medium service
                    service_duration = task_dist[task_id-1] / speed_vals[service_speed]
                    
                    # Return to depot check (simplified)
                    if earliest_start + service_duration <= problem_state['planning_horizon']:
                        # Create Operator
                        return AppendTaskOperator(
                            tugboat_ids=[t['id'] for t in selected_tugs],
                            task_id=task_id,
                            start_time=earliest_start,
                            service_speed=service_speed,
                            transit_speeds_to=[transit_speed] * len(selected_tugs)
                        ), algorithm_data

    # 5. Fallback: If no high-HP task can be assigned, try any single task with fast transit
    for task_id in unsolved_tasks:
        for k in range(num_tugs):
            if tug_hp[k] >= task_min_hp[task_id-1]:
                last_node, ready_time = get_tug_end_info(k, sol)
                dist = dist_mtx.get(f"{last_node if last_node != -1 else 0}_{task_id}", 9999.0)
                
                # Try fast transit to force insertion
                arrival = ready_time + (dist / speed_vals[2])
                start_t = max(arrival, task_tw_l[task_id-1])
                
                if start_t <= task_tw_u[task_id-1]:
                    return AppendTaskOperator(
                        tugboat_ids=[k],
                        task_id=task_id,
                        start_time=start_t,
                        service_speed=1,
                        transit_speeds_to=[2]
                    ), algorithm_data

    return None, algorithm_data
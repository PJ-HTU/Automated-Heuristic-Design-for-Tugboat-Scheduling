import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_multi_tug_packing_v8x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on high-demand task packing using a 'Best-Fit' horsepower strategy 
    combined with adaptive speed selection to maximize task coverage.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    solution = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Sort tasks by a 'Difficulty Score' (Tight window + High HP requirement)
    # Instance 22 often benefits from handling middle-range window tasks first to avoid blocking
    def get_task_priority(t_idx):
        idx = t_idx - 1
        tw_width = task_tw_u[idx] - task_tw_l[idx]
        # Priority: Earlier start, then tighter window, then higher HP
        return (task_tw_l[idx], tw_width, -task_min_hp[idx])

    unsolved_tasks.sort(key=get_task_priority)

    # 4. Helper to find current tugboat status (location and time)
    def get_tug_status(sol, k):
        route = sol.routes[k]
        if not route:
            return -1, 0.0 # At depot, time 0
        last_task = route[-1]
        # Calculate when the tug finishes the last task
        start_t = sol.task_start_times[last_task]
        s_speed = sol.task_service_speeds[last_task]
        duration = task_dist[last_task-1] / speed_vals[s_speed]
        return last_task, start_t + duration

    # 5. Try to find a feasible insertion for the highest priority task
    for task_id in unsolved_tasks:
        t_idx = task_id - 1
        max_k = task_max_tugs[t_idx]
        min_hp_req = task_min_hp[t_idx]
        
        # Candidate tugboats: sort by HP to use 'Best-Fit' (smallest sufficient HP)
        available_tugs = []
        for k in range(num_tugs):
            last_node, ready_time = get_tug_status(solution, k)
            # Distance from last node to current task
            node_key = f"{'0' if last_node == -1 else last_node}_{task_id}"
            dist = dist_matrix.get(node_key, 9999.0)
            
            # Estimate earliest arrival at fast speed
            travel_time = dist / speed_vals[2]
            earliest_start = max(ready_time + travel_time, task_tw_l[t_idx])
            
            if earliest_start <= task_tw_u[t_idx]:
                available_tugs.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'earliest_start': earliest_start,
                    'dist': dist
                })
        
        # Sort tugs by HP (ascending) to preserve large tugs for harder tasks
        available_tugs.sort(key=lambda x: x['hp'])
        
        # Try to form a team of tugboats
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in available_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['earliest_start'])
            
            if current_hp >= min_hp_req and len(selected_tugs) <= max_k:
                # Potential match found!
                # Determine speeds
                # Transit speed: try to arrive exactly at latest_arrival using available tugs
                transit_speeds = []
                for s_tug_id in selected_tugs:
                    last_node, ready_time = get_tug_status(solution, s_tug_id)
                    node_key = f"{'0' if last_node == -1 else last_node}_{task_id}"
                    d = dist_matrix.get(node_key, 0.0)
                    needed_time = latest_arrival - ready_time
                    
                    # Choose slowest speed that meets the deadline
                    chosen_v = 2
                    for v_idx in [0, 1, 2]:
                        if speed_vals[v_idx] > 0 and (d / speed_vals[v_idx]) <= needed_time + 1e-5:
                            chosen_v = v_idx
                            break
                    transit_speeds.append(chosen_v)
                
                # Service speed: choose medium (1) as default for fuel efficiency 
                # unless time is tight
                service_speed = 1
                if latest_arrival + (task_dist[t_idx] / speed_vals[1]) > problem_state['planning_horizon']:
                    service_speed = 2
                
                # Create the operator
                from .operators import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival,
                    service_speed=service_speed,
                    transit_speeds_to=transit_speeds,
                    transit_speeds_from=1 # Default medium for return
                )
                
                # Update algorithm data for tracking
                algorithm_data['last_task_served'] = task_id
                algorithm_data['packing_efficiency'] = current_hp / min_hp_req
                
                return op, algorithm_data
            
            if len(selected_tugs) >= max_k:
                break # Cannot add more tugs to this task

    return None, algorithm_data
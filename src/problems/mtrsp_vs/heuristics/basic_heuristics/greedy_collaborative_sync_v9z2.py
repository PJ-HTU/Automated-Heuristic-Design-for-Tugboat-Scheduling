import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_collaborative_sync_v9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for instances where tasks require collaborative HP from multiple tugboats.
    It focuses on synchronizing tugboat arrivals and selecting optimal speeds to minimize fuel
    while satisfying tight time windows and HP requirements.
    
    Strategy:
    1. Identify unserved tasks and sort them by time window urgency and HP demand.
    2. For each task, identify a 'coalition' of tugboats that can reach the task within the window.
    3. Optimize speed levels (transit and service) to minimize fuel while ensuring the HP requirement is met.
    4. Use the InsertTaskOperator to assign the task to the coalition.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Sort tasks by lower time window then HP demand
    unserved_tasks.sort(key=lambda x: (problem_state['task_time_window_lower'][x-1], 
                                      problem_state['task_min_horsepower'][x-1]))

    # Helper to get tugboat's current end time and location
    def get_tug_status(tid, sol):
        route = sol.routes[tid]
        if not route:
            return 0.0, -1 # -1 represents depot 0
        last_task = route[-1]
        # Calculate arrival at last task exit
        start_time = sol.task_start_times[last_task]
        service_speed = sol.task_service_speeds[last_task]
        service_dist = problem_state['task_service_distance'][last_task-1]
        service_time = service_dist / problem_state['speed_values'][service_speed]
        return start_time + service_time, last_task

    # 2. Try to schedule the most urgent task
    for task_id in unserved_tasks:
        min_hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_allowed = problem_state['task_max_tugs'][task_id-1]
        a_s = problem_state['task_time_window_lower'][task_id-1]
        b_s = problem_state['task_time_window_upper'][task_id-1]
        
        # Evaluate all tugboats for this task
        candidate_tugs = []
        for tid in range(num_tugs):
            curr_time, curr_loc = get_tug_status(tid, current_sol)
            
            # Distance from current location to task entrance
            loc_key = f"{0 if curr_loc == -1 else curr_loc}_{task_id}"
            dist = problem_state['distance_matrix'].get(loc_key, 1000.0)
            
            # Earliest arrival at fast speed
            min_transit_time = dist / problem_state['speed_values'][2]
            earliest_start = max(a_s, curr_time + min_transit_time)
            
            if earliest_start <= b_s:
                candidate_tugs.append({
                    'id': tid,
                    'earliest_start': earliest_start,
                    'hp': problem_state['tugboat_horsepower'][tid],
                    'dist': dist,
                    'curr_time': curr_time
                })
        
        # Sort candidates by earliest arrival
        candidate_tugs.sort(key=lambda x: x['earliest_start'])
        
        # Try to form a coalition
        selected_tugs = []
        current_hp = 0.0
        latest_arrival_in_coalition = a_s
        
        for tug in candidate_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            latest_arrival_in_coalition = max(latest_arrival_in_coalition, tug['earliest_start'])
            
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
                # Found a potential coalition!
                # 3. Determine speeds and timing
                start_time = latest_arrival_in_coalition
                service_speed = 1 # Default to medium for balance
                
                t_ids = [t['id'] for t in selected_tugs]
                t_speeds_to = []
                for t in selected_tugs:
                    # Calculate required transit speed to hit start_time
                    req_time = start_time - t['curr_time']
                    if req_time <= 0:
                        t_speeds_to.append(0)
                        continue
                    
                    req_v = t['dist'] / req_time
                    if req_v <= problem_state['speed_values'][0]:
                        t_speeds_to.append(0)
                    elif req_v <= problem_state['speed_values'][1]:
                        t_speeds_to.append(1)
                    else:
                        t_speeds_to.append(2)
                
                # Transit back to depot speeds
                t_speeds_from = [1] * len(selected_tugs)
                
                # Use AppendTaskOperator (since we checked end of routes)
                from .operators import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=t_ids,
                    task_id=task_id,
                    start_time=start_time,
                    service_speed=service_speed,
                    transit_speeds_to=t_speeds_to,
                    transit_speeds_from=t_speeds_from
                )
                return op, algorithm_data
            
            if len(selected_tugs) >= max_tugs_allowed:
                break

    return None, algorithm_data
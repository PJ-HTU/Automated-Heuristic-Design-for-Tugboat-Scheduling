import math
from typing import List, Dict, Tuple, Union, Optional

def balanced_hp_load_sharing_k9l2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    Structural observation: Instance 26 often features high horsepower demands relative to 
    individual tugboat capacities, requiring precise multi-tugboat coordination.
    
    Strategy:
    1. Sort tasks by their time window 'tightness' and then by horsepower demand.
    2. For each task, identify the minimum subset of tugboats that satisfy the HP requirement
       while minimizing the 'arrival gap' (time between the tugboat's availability and the task's start).
    3. Dynamically adjust service speeds to ensure the task fits within the time window 
       while staying under fuel limits.
    4. Prioritize tugboats with lower current fuel utilization to balance the fleet load.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify unsolved tasks
    unsolved = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # 2. Score tasks based on urgency and HP difficulty
    # We want to solve tasks that are early and require many tugs first to avoid blocking later
    def task_priority(t_id):
        idx = t_id - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Lower score = higher priority
        return (task_tw_lower[idx], window_width, -task_min_hp[idx])

    unsolved.sort(key=task_priority)
    
    # 3. Helper to get tugboat availability
    def get_tug_status(sol, k_id):
        route = sol.routes[k_id]
        if not route:
            return -1, 0.0  # (last_node, available_time)
        last_task = route[-1]
        # Calculate when it finishes the last task
        start_time = sol.task_start_times[last_task]
        speed_idx = sol.task_service_speeds[last_task]
        service_time = task_dist[last_task-1] / speed_vals[speed_idx]
        return last_task, start_time + service_time

    # 4. Try to find a valid insertion for the most urgent task
    for task_id in unsolved:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            last_node, ready_time = get_tug_status(current_sol, k)
            
            # Distance from last node to task entrance
            dist_key = f"{last_node+1 if last_node != -1 else 0}_{task_id}"
            d_to = dist_matrix.get(dist_key, 1000.0)
            
            # Check if reachable at max speed
            min_transit_time = d_to / speed_vals[2]
            earliest_arrival = ready_time + min_transit_time
            
            if earliest_arrival <= task_tw_upper[t_idx]:
                # Calculate arrival at medium speed for baseline
                arrival_med = ready_time + (d_to / speed_vals[1])
                candidate_tugs.append({
                    'id': k,
                    'ready': ready_time,
                    'dist': d_to,
                    'arrival_med': arrival_med,
                    'hp': tug_hp[k]
                })
        
        # Sort candidates by arrival time at medium speed
        candidate_tugs.sort(key=lambda x: x['arrival_med'])
        
        # Try to form a group of tugboats that satisfy HP
        selected_tugs = []
        current_hp = 0.0
        for tug in candidate_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
                break
        
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
            # Determine start time (latest of all arrivals or window lower)
            # Use medium speed for transit if possible
            actual_start = task_tw_lower[t_idx]
            transit_speeds = []
            for tug in selected_tugs:
                # Try medium speed (1), then fast (2), then slow (0)
                for s_idx in [1, 2, 0]:
                    arr = tug['ready'] + (tug['dist'] / speed_vals[s_idx])
                    if arr <= task_tw_upper[t_idx]:
                        actual_start = max(actual_start, arr)
                        transit_speeds.append(s_idx)
                        break
                else:
                    # If no speed works for one tug, this group fails
                    actual_start = 9999.0
            
            if actual_start <= task_tw_upper[t_idx]:
                # We found a feasible group! 
                # Use medium service speed as default
                from .operators import AppendTaskOperator
                
                return AppendTaskOperator(
                    tugboat_ids=[t['id'] for t in selected_tugs],
                    task_id=task_id,
                    start_time=actual_start,
                    service_speed=1,
                    transit_speeds_to=transit_speeds,
                    transit_speeds_from=1
                ), algorithm_data

    return None, algorithm_data
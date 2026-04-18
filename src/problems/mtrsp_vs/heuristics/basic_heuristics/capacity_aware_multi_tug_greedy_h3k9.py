import random
from typing import List, Dict, Union, Optional, Tuple

def capacity_aware_multi_tug_greedy_h3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on high-horsepower demand tasks that require multi-tug coordination 
    while balancing fuel capacity constraints through speed level optimization.
    
    Instance #22 characteristics (inferred):
    - Multi-tugboat requirements are critical.
    - Low differentiation suggests standard greedy approaches fail to find 
      the right combination of tugboats for high-HP tasks.
    """
    
    # 1. Extract state information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    current_solution = problem_state['current_solution']
    
    # Identify solved tasks
    solved_tasks = set(current_solution.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        # No more tasks to solve, return a dummy or no-op (though usually we won't be called)
        return None, algorithm_data

    # 2. Prioritize tasks
    # For Instance 22, we prioritize tasks based on a weighted score of HP demand and TW tightness
    task_scores = []
    for t_idx in unsolved_tasks:
        idx = t_idx - 1
        hp_demand = problem_state['task_min_horsepower'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        # High HP and Tight TW (small width) get higher priority
        score = hp_demand / (tw_width + 0.1)
        task_scores.append((score, t_idx))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Find feasible assignment for the highest priority task
    for _, task_id in task_scores:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_start = problem_state['task_time_window_lower'][idx]
        tw_end = problem_state['task_time_window_upper'][idx]
        
        # Candidate tugboats: Sort by current available time and remaining fuel
        tugboat_candidates = []
        for k in range(num_tugboats):
            route = current_solution.routes[k]
            # Determine current time and position of tugboat k
            if not route:
                curr_time = 0.0
                curr_pos = -1 # Depot
            else:
                last_task = route[-1]
                curr_time = current_solution.task_start_times[last_task]
                # Add service time
                s_speed = current_solution.task_service_speeds[last_task]
                curr_time += problem_state['task_service_distance'][last_task-1] / problem_state['speed_values'][s_speed]
                curr_pos = last_task
            
            tugboat_candidates.append({
                'id': k,
                'curr_time': curr_time,
                'curr_pos': curr_pos,
                'hp': problem_state['tugboat_horsepower'][k]
            })
            
        # Sort tugboats by arrival time to the task
        # We try to use tugboats that finish early
        tugboat_candidates.sort(key=lambda x: x['curr_time'])
        
        # Try to find a subset of tugboats that satisfy HP and Time
        # Speed levels: 0=slow, 1=medium, 2=fast
        # For transit, we try medium (1) first, then fast (2) if needed to meet TW
        for transit_speed in [1, 2, 0]:
            selected_tugs = []
            total_hp = 0.0
            latest_arrival = 0.0
            
            for tug in tugboat_candidates:
                # Calculate transit time
                dist_key = f"{tug['curr_pos'] if tug['curr_pos'] != -1 else 0}_{task_id}"
                dist = problem_state['distance_matrix'].get(dist_key, 1000.0)
                arrival_at_task = tug['curr_time'] + (dist / problem_state['speed_values'][transit_speed])
                
                if arrival_at_task <= tw_end:
                    selected_tugs.append(tug)
                    total_hp += tug['hp']
                    latest_arrival = max(latest_arrival, arrival_at_task)
                    
                if total_hp >= min_hp and len(selected_tugs) <= max_tugs:
                    # Found a valid group!
                    start_time = max(latest_arrival, tw_start)
                    
                    # Choose service speed (prefer slow to save fuel if time allows)
                    service_speed = 0
                    for s_lvl in [0, 1, 2]:
                        s_time = problem_state['task_service_distance'][idx] / problem_state['speed_values'][s_lvl]
                        if start_time + s_time <= problem_state['planning_horizon']:
                            service_speed = s_lvl
                            break
                    
                    # Construct Operator
                    tug_ids = [t['id'] for t in selected_tugs]
                    
                    # Create AppendTaskOperator
                    # Note: transit_speeds_from defaults to 1 (medium) in AppendTaskOperator
                    from mtrsp_vs_operators import AppendTaskOperator
                    
                    op = AppendTaskOperator(
                        tugboat_ids=tug_ids,
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=service_speed,
                        transit_speeds_to=[transit_speed] * len(tug_ids),
                        transit_speeds_from=1 
                    )
                    
                    # Update algorithm data for potential tracking
                    algorithm_data['last_task_served'] = task_id
                    algorithm_data['last_tug_count'] = len(tug_ids)
                    
                    return op, algorithm_data
                    
                if len(selected_tugs) >= max_tugs:
                    # Can't add more tugs to this task, but HP not met
                    break

    # If no task can be appended, return None
    return None, algorithm_data
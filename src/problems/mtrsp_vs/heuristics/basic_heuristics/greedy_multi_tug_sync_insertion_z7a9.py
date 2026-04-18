import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_multi_tug_sync_insertion_z7a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Analysis of Instance #26 characteristics:
    - High task density with overlapping time windows.
    - Low CV (differentiation) suggests that standard slack-based heuristics are stuck in local optima.
    - The bottleneck is likely efficient tugboat synchronization for high-HP tasks.
    
    Strategy:
    1. Identify unexecuted tasks and prioritize them by a 'density-weighted' score.
    2. For each task, find the smallest group of tugboats that can satisfy HP requirements.
    3. Synchronize their arrival using 'Slow' transit speeds if it helps fit the task into 
       existing schedules without violating subsequent tasks, or 'Fast' if deadlines are tight.
    4. Explicitly optimize service speed to minimize fuel while respecting the planning horizon.
    """
    
    solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify unsolved tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # Sort tasks by a combination of HP demand (hardest first) and Time Window tightness
    def task_priority(t_id):
        idx = t_id - 1
        hp_demand = problem_state['task_min_horsepower'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        # High HP and small TW width = higher priority
        return -hp_demand / (tw_width + 0.1)

    unsolved_tasks.sort(key=task_priority)

    # 2. Try to insert the best candidate
    for task_id in unsolved_tasks:
        t_idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][t_idx]
        max_tugs_allowed = problem_state['task_max_tugs'][t_idx]
        a_s = problem_state['task_time_window_lower'][t_idx]
        b_s = problem_state['task_time_window_upper'][t_idx]
        d_s = problem_state['task_service_distance'][t_idx]
        
        # Find available tugboats and their current status
        tug_availability = []
        for k in range(num_tugs):
            route = solution.routes[k]
            if not route:
                last_node = -1 # Depot 0
                available_time = 0.0
            else:
                last_task = route[-1]
                # Calculate end time of last task
                last_speed_idx = solution.task_service_speeds[last_task]
                last_service_time = problem_state['task_service_distance'][last_task-1] / problem_state['speed_values'][last_speed_idx]
                available_time = solution.task_start_times[last_task] + last_service_time
                last_node = last_task
            
            tug_availability.append({
                'id': k,
                'last_node': last_node,
                'time': available_time,
                'hp': problem_state['tugboat_horsepower'][k]
            })

        # Sort tugboats by availability time
        tug_availability.sort(key=lambda x: x['time'])

        # Try to find a subset of tugboats that can cover the HP
        chosen_tugs = []
        current_hp = 0.0
        
        for tug in tug_availability:
            chosen_tugs.append(tug)
            current_hp += tug['hp']
            if current_hp >= min_hp:
                break
        
        if current_hp < min_hp or len(chosen_tugs) > max_tugs_allowed:
            continue # Try next task

        # 3. Synchronize start time and determine speeds
        # Latest available time among chosen tugs + transit
        earliest_start = a_s
        transit_speeds_to = []
        
        possible = True
        for tug in chosen_tugs:
            node_from = '0' if tug['last_node'] == -1 else str(tug['last_node'])
            dist_key = f"{node_from}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 9999.0)
            
            # Try to arrive as early as possible (Fast speed = index 2)
            transit_time = dist / problem_state['speed_values'][2]
            arrival = tug['time'] + transit_time
            earliest_start = max(earliest_start, arrival)
            transit_speeds_to.append(2) # Default to fast to maximize task completion

        # Check if synchronized start fits in time window
        if earliest_start > b_s:
            # Try to see if we can still make it, but likely not if fast speed failed
            continue
            
        # 4. Determine service speed (Try slow first to save fuel, then medium/fast if needed for T_max)
        service_speed = 0
        for s_speed in range(3):
            service_time = d_s / problem_state['speed_values'][s_speed]
            if earliest_start + service_time <= problem_state['planning_horizon']:
                service_speed = s_speed
                break
        else:
            continue # Cannot finish before planning horizon

        # If we reached here, we found a valid insertion
        tugboat_ids = [t['id'] for t in chosen_tugs]
        
        # Final check: transit back to depot (optional but good for fuel capacity check)
        # For simplicity in this heuristic, we use transit_speeds_from = 1 (medium)
        
        return AppendTaskOperator(
            tugboat_ids=tugboat_ids,
            task_id=task_id,
            start_time=earliest_start,
            service_speed=service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=1
        ), algorithm_data

    return None, algorithm_data
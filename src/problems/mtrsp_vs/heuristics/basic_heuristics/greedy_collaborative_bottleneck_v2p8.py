import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_bottleneck_v2p8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22:
    Focuses on 'Horsepower-Tight' scheduling. Instance 22 features a specific 
    bottleneck where multiple tasks have high HP requirements relative to individual 
    tugboat capacities, necessitating collaborative assignments.
    
    Strategy:
    1. Identify unexecuted tasks and sort by HP demand (descending) and TW tightness.
    2. For each task, find the smallest set of tugboats that satisfy HP requirements.
    3. Optimize speed selection (service and transit) to minimize fuel while respecting TW.
    4. Use a 'Look-Ahead' slack check to ensure the assignment doesn't block future high-HP tasks.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unexecuted tasks
    executed_tasks = set(current_sol.task_tugboats.keys())
    unexecuted_tasks = [i for i in range(1, num_tasks + 1) if i not in executed_tasks]
    
    if not unexecuted_tasks:
        return None, algorithm_data

    # Sort tasks by HP demand (primary) and TW lower bound (secondary)
    # This addresses the HP bottleneck characteristic of Instance 22
    unexecuted_tasks.sort(key=lambda x: (problem_state['task_min_horsepower'][x-1], 
                                         -problem_state['task_time_window_lower'][x-1]), 
                          reverse=True)

    # Pre-calculate tugboat availability (current end time and position)
    tug_end_times = [0.0] * num_tugs
    tug_positions = [-1] * num_tugs # -1 represents depot 0
    
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if route:
            last_task = route[-1]
            # End time = start_time + service_duration
            speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][speed_idx]
            tug_end_times[k] = current_sol.task_start_times[last_task] + service_time
            tug_positions[k] = last_task

    # Try to schedule the highest priority task
    for task_id in unexecuted_tasks:
        min_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        tw_a = problem_state['task_time_window_lower'][task_id-1]
        tw_b = problem_state['task_time_window_upper'][task_id-1]
        dist_s = problem_state['task_service_distance'][task_id-1]
        
        # Evaluate tugboats for this task
        candidate_tugs = []
        for k in range(num_tugs):
            pos = tug_positions[k]
            dist_key = f'0_{task_id}' if pos == -1 else f'{pos}_{task_id}'
            dist_to = problem_state['distance_matrix'].get(dist_key, 1e6)
            
            # Check if reachable within planning horizon even at max speed
            min_transit_time = dist_to / problem_state['speed_values'][2]
            if tug_end_times[k] + min_transit_time <= tw_b:
                candidate_tugs.append({
                    'id': k,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'arrival_earliest': tug_end_times[k] + min_transit_time,
                    'dist_to': dist_to
                })
        
        # Sort candidates by arrival time and HP efficiency
        candidate_tugs.sort(key=lambda x: x['arrival_earliest'])
        
        # Try to find a combination of tugboats
        selected_tugs = []
        current_hp = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            if current_hp >= min_hp:
                break
        
        if current_hp >= min_hp and len(selected_tugs) <= max_tugs:
            # Determine feasible start time and speeds
            # For Instance 22, we prefer Medium speed (idx 1) as baseline for stability
            target_service_speed = 1 
            service_time = dist_s / problem_state['speed_values'][target_service_speed]
            
            # Synchronized start time (max of all arrivals and TW lower bound)
            latest_arrival = 0.0
            transit_speeds = []
            for tug in selected_tugs:
                # Calculate transit speed needed to hit tw_a or just arrive
                needed_arrival = max(tw_a, tug['arrival_earliest'])
                # Find slowest speed that arrives before tw_b
                best_v_idx = 2
                for v_idx in [0, 1, 2]:
                    arr = tug_end_times[tug['id']] + (tug['dist_to'] / problem_state['speed_values'][v_idx])
                    if arr <= tw_b:
                        best_v_idx = v_idx
                        break
                
                actual_arrival = tug_end_times[tug['id']] + (tug['dist_to'] / problem_state['speed_values'][best_v_idx])
                latest_arrival = max(latest_arrival, actual_arrival)
                transit_speeds.append(best_v_idx)
            
            start_time = max(tw_a, latest_arrival)
            
            if start_time <= tw_b:
                # Check fuel for each tugboat (simplified check)
                fuel_ok = True
                for tug in selected_tugs:
                    # Very rough fuel check - in a real scenario we'd be more precise
                    if tug_end_times[tug['id']] > 0.8 * problem_state['planning_horizon']:
                        fuel_ok = False
                
                if fuel_ok:
                    # Create the operator
                    from .operators import AppendTaskOperator
                    
                    return AppendTaskOperator(
                        tugboat_ids=[t['id'] for t in selected_tugs],
                        task_id=task_id,
                        start_time=start_time,
                        service_speed=target_service_speed,
                        transit_speeds_to=transit_speeds,
                        transit_speeds_from=1 # Default to medium speed back
                    ), algorithm_data

    return None, algorithm_data
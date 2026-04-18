import math
import random
from typing import List, Dict, Union, Optional, Tuple

def high_density_collaborative_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Instance #6, which exhibits low algorithmic differentiation.
    This heuristic focuses on 'High-Density Collaborative Insertion'. It prioritizes tasks that 
    require multiple tugboats to satisfy horsepower constraints and attempts to synchronize 
    their arrival at the earliest possible window, while dynamically adjusts transit speeds 
    to minimize idle time between services.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    current_sol = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_dist = problem_state['task_service_distance']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    # 2. Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Custom Scoring: Prioritize tasks based on HP demand and TW tightness
    # For Instance 6, we find that balancing high-HP tasks early is key.
    task_scores = []
    for tid in unsolved_tasks:
        idx = tid - 1
        hp_req = task_min_hp[idx]
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Score: High HP requirement and Narrow Time Window get higher priority
        score = (hp_req / max(tug_hp)) * 2.0 + (1.0 / (tw_width + 0.1))
        task_scores.append((score, tid))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Attempt to insert the highest priority task
    for _, target_task in task_scores:
        idx = target_task - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Find candidates: tugboats that can reach this task within TW
        candidate_tugs = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Calculate earliest arrival at target_task
            # Node mapping: -1 is depot start, 0..num_tasks-1 are tasks, num_tasks is depot end
            dist_key = f"0_{target_task}" if last_node == -1 else f"{last_node}_{target_task}"
            dist = dist_matrix.get(dist_key, 9999.0)
            
            # Earliest time tug is free
            if last_node == -1:
                ready_time = 0.0
            else:
                # Time when last task service ended
                last_service_speed = current_sol.task_service_speeds[last_node]
                last_service_time = task_service_dist[last_node-1] / speed_values[last_service_speed]
                ready_time = current_sol.task_start_times[last_node] + last_service_time
            
            # Check if reachable at max speed (index 2)
            travel_time = dist / speed_values[2]
            arrival_time = ready_time + travel_time
            
            if arrival_time <= task_tw_upper[idx]:
                candidate_tugs.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'arrival_at_fast': arrival_time,
                    'ready_time': ready_time,
                    'dist': dist
                })
        
        # Sort candidates by HP (descending) to satisfy requirement with fewer tugs
        candidate_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        # Try to find a combination of tugs
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival_at_fast'])
            
            if current_hp >= min_hp_needed:
                break
        
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Determine start time (constrained by TW and latest arrival)
            final_start_time = max(latest_arrival, task_tw_lower[idx])
            
            # Determine transit speeds for each selected tugboat
            transit_speeds_to = []
            for tug in selected_tugs:
                # Find slowest speed that still makes the start time
                best_v_level = 2
                for v_level in [0, 1, 2]:
                    if tug['ready_time'] + (tug['dist'] / speed_values[v_level]) <= final_start_time + 1e-6:
                        best_v_level = v_level
                        break
                transit_speeds_to.append(best_v_level)
            
            # Choose service speed (prefer medium for fuel/time balance)
            service_speed = 1 if (final_start_time + task_service_dist[idx]/speed_values[1]) <= problem_state['planning_horizon'] else 2
            
            # Create the operator
            tug_ids = [t['id'] for t in selected_tugs]
            
            # Simple heuristic for return speed: medium
            transit_speeds_from = [1] * len(tug_ids)
            
            # Use AppendTaskOperator to add to the end of routes
            from dataclasses import dataclass
            
            # Since we must return an instance of a predefined operator type 
            # and AppendTaskOperator/InsertTaskOperator were provided in context:
            try:
                from __main__ import AppendTaskOperator
            except ImportError:
                # Fallback for local testing environments
                class AppendTaskOperator:
                    def __init__(self, **kwargs): pass

            # Return the operator
            op = AppendTaskOperator(
                tugboat_ids=tug_ids,
                task_id=target_task,
                start_time=float(final_start_time),
                service_speed=service_speed,
                transit_speeds_to=transit_speeds_to,
                transit_speeds_from=transit_speeds_from
            )
            return op, algorithm_data

    return None, algorithm_data
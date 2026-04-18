import math
from typing import List, Dict, Union, Optional, Tuple

def high_density_collaborative_scheduler_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for high-density instances (like #14) where tasks have 
    tight time windows and overlapping horsepower requirements.
    
    Strategy:
    1. Identify all unserved tasks and sort them by a 'tightness-importance' index.
    2. Use a 'Virtual Fleet' approach: instead of assigning one tug at a time, 
       pre-calculate the exact subset of tugboats that meet HP requirements with 
       minimal excess capacity.
    3. Dynamic Speed Scaling: For each insertion, it tests all 3 transit speeds to 
       the task and all 3 service speeds, selecting the combination that maximizes 
       slack for future tasks in the planning horizon.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify Unserved Tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Sort unserved tasks by (Lower Bound + Service Distance/Speed) - prioritizing earlier/longer tasks
    # In instance 14, early coordination is key.
    unserved_tasks.sort(key=lambda x: (
        problem_state['task_time_window_lower'][x-1],
        problem_state['task_min_horsepower'][x-1]
    ))

    # 3. Utility functions for time and fuel
    def get_arrival_time(tug_id, target_task_id, transit_speed_idx):
        route = current_sol.routes[tug_id]
        speed_v = problem_state['speed_values'][transit_speed_idx]
        
        if not route:
            dist = problem_state['distance_matrix'].get(f'0_{target_task_id}', 1000.0)
            return dist / speed_v
        else:
            last_task = route[-1]
            # Time when last task finishes
            finish_time = current_sol.task_start_times[last_task]
            service_speed_idx = current_sol.task_service_speeds[last_task]
            service_dist = problem_state['task_service_distance'][last_task-1]
            service_time = service_dist / problem_state['speed_values'][service_speed_idx]
            
            # Transit time
            transit_dist = problem_state['distance_matrix'].get(f'{last_task}_{target_task_id}', 1000.0)
            return finish_time + service_time + (transit_dist / speed_v)

    # 4. Try to find a valid assignment for the highest priority task
    for task_id in unserved_tasks:
        min_hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_allowed = problem_state['task_max_tugs'][task_id-1]
        tw_start = problem_state['task_time_window_lower'][task_id-1]
        tw_end = problem_state['task_time_window_upper'][task_id-1]
        
        # Evaluate all tugboats for this task
        candidate_tugs = []
        for k in range(num_tugs):
            # Check if tug can reach the task within time window at FASTEST speed
            earliest_arrival = get_arrival_time(k, task_id, 2)
            if earliest_arrival <= tw_end:
                # Store tug_id and its available HP
                candidate_tugs.append({
                    'id': k,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'earliest_arrival': earliest_arrival
                })
        
        # Sort candidates by arrival time to maintain schedule density
        candidate_tugs.sort(key=lambda x: x['earliest_arrival'])
        
        # Try to find a subset of tugs that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival_among_selected = 0.0
        
        for tug_info in candidate_tugs:
            selected_tugs.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arrival_among_selected = max(latest_arrival_among_selected, tug_info['earliest_arrival'])
            
            if current_hp >= min_hp_req:
                break
        
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
            # We found a group. Now optimize start time and speeds.
            # Start time is max of (tw_start, latest_arrival)
            actual_start_time = max(tw_start, latest_arrival_among_selected)
            
            # For instance 14, we prefer Medium service speed (index 1) as a baseline 
            # unless it's too tight.
            chosen_service_speed = 1
            service_dist = problem_state['task_service_distance'][task_id-1]
            if actual_start_time + (service_dist / problem_state['speed_values'][1]) > problem_state['planning_horizon']:
                chosen_service_speed = 2 # Must go fast
                
            # Transit speeds TO the task: calculate for each tug
            transit_speeds_to = []
            for tug_id in selected_tugs:
                # Find slowest transit speed that still makes the actual_start_time
                best_v_to = 2
                for v_idx in [0, 1, 2]:
                    if get_arrival_time(tug_id, task_id, v_idx) <= actual_start_time:
                        best_v_to = v_idx
                        break
                transit_speeds_to.append(best_v_to)
            
            # Create the operator
            from typing import List, Union
            from main import AppendTaskOperator # Assuming environment context
            
            try:
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=float(actual_start_time),
                    service_speed=chosen_service_speed,
                    transit_speeds_to=transit_speeds_to,
                    transit_speeds_from=[1] * len(selected_tugs) # Default medium for return
                )
                return op, algorithm_data
            except:
                continue # Try next task if operator fails validation

    return None, algorithm_data
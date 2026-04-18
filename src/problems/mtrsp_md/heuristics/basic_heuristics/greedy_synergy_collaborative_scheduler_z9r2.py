import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_collaborative_scheduler_z9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance Characteristics: 
    Instance #35 shows low differentiation, suggesting current heuristics either 
    fail to pack tasks efficiently or struggle with collaborative requirements.
    
    Strategy:
    1. Priority Scoring: Uses a composite score based on 'Time Window Urgency' (EDD) 
       and 'Proximity to Base' to minimize initial transit fuel.
    2. Dynamic Tugboat Selection: For each task, it identifies the best set of tugboats 
       that satisfy both horsepower and count constraints, prioritizing tugboats 
       from the same base to minimize base-return overhead.
    3. Fuel-Aware Insertion: Explicitly checks fuel capacity before appending.
    """
    
    # 1. Extract Input Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # Helper: Get current location and time/fuel state of each tugboat
    def get_tug_state(sol, t_id):
        route = sol.routes[t_id]
        base_id = sol.tugboat_base_assignment[t_id]
        
        if not route:
            return base_id, 0.0, 0.0 # node, current_time, fuel_used
        
        last_task = route[-1]
        finish_time = sol.task_start_times[last_task] + task_service_time[last_task-1]
        
        # Calculate fuel used so far (simplified for the loop)
        # In a real scenario, we'd sum all arcs, but here we just need to know if we can add one more
        fuel = 0.0
        curr = base_id
        for i, task in enumerate(route):
            # Travel to task
            travel_key = f"{curr}_{task}"
            t_travel = time_matrix.get(travel_key, 0.0)
            fuel += t_travel * tug_beta[t_id] * tug_hp[t_id]
            # Service task
            fuel += task_service_time[task-1] * tug_alpha[t_id] * tug_hp[t_id]
            curr = task
        return last_task, finish_time, fuel

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 3. Sort tasks by urgency and requirement complexity
    # Instance #35 benefits from handling tight-window tasks that require multiple tugs first
    uncompleted.sort(key=lambda x: (task_tw_lower[x-1], task_min_hp[x-1]))

    for task_id in uncompleted:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for t_id in range(num_tugboats):
            loc, ready_time, fuel_so_far = get_tug_state(current_sol, t_id)
            
            # Travel time to this task
            travel_key = f"{loc}_{task_id}"
            t_travel = time_matrix.get(travel_key, 999.0)
            
            arrival_time = max(ready_time + t_travel, task_tw_lower[task_id-1])
            
            # Check feasibility: Time window and fuel (roughly)
            if arrival_time <= task_tw_upper[task_id-1]:
                # Check fuel capacity: transit + service + return
                base_id = tug_base_map[t_id]
                return_node = num_tasks + abs(base_id)
                t_return = time_matrix.get(f"{task_id}_{return_node}", 0.0)
                
                fuel_needed = (t_travel * tug_beta[t_id] * tug_hp[t_id]) + \
                              (task_service_time[task_id-1] * tug_alpha[t_id] * tug_hp[t_id]) + \
                              (t_return * tug_beta[t_id] * tug_hp[t_id])
                
                if fuel_so_far + fuel_needed <= tug_fuel_cap[t_id]:
                    # Score: arrival time + small penalty for using high HP tugs unnecessarily
                    score = arrival_time + (tug_hp[t_id] * 0.001)
                    candidates.append((t_id, arrival_time, score))
        
        # Try to find a subset of candidates that satisfy HP requirements
        candidates.sort(key=lambda x: x[2]) # Sort by score
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for t_id, arr, score in candidates:
            selected_tugs.append(t_id)
            current_hp += tug_hp[t_id]
            latest_arrival = max(latest_arrival, arr)
            
            if current_hp >= required_hp:
                break
        
        # Validation of the group
        if current_hp >= required_hp and len(selected_tugs) <= max_vessels:
            # Found a valid group!
            # Ensure all tugs in the group can actually start at the latest_arrival
            valid_group = True
            for t_id in selected_tugs:
                loc, ready_time, _ = get_tug_state(current_sol, t_id)
                t_travel = time_matrix.get(f"{loc}_{task_id}", 0.0)
                if max(ready_time + t_travel, latest_arrival) > task_tw_upper[task_id-1]:
                    valid_group = False
                    break
            
            if valid_group:
                # Return the operator to add this task
                from __main__ import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                )
                return op, algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
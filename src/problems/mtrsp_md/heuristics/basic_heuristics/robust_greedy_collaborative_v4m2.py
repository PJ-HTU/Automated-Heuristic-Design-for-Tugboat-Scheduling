import numpy as np
from typing import List, Dict, Union, Tuple

def robust_greedy_collaborative_v4m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic with strict feasibility checks for MTRSP-MB.
    Fixes: Base capacity, Fuel capacity, and Return-to-base timing constraints.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity'] # indexed 0 to p-1
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    sol = problem_state['current_solution']
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Pre-calculate current state of resources
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [0] * num_tugboats 
    tugboat_fuel_used = [0.0] * num_tugboats
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
    
    for t_id in range(num_tugboats):
        route = sol.routes[t_id]
        b_origin = tug_base[t_id]
        if not route:
            tugboat_locs[t_id] = b_origin
            tugboat_times[t_id] = 0.0
        else:
            base_usage[b_origin] += 1
            prev_loc = b_origin
            for task in route:
                # Travel Fuel
                t_travel = time_matrix.get(f"{prev_loc}_{task}", 1e6)
                tugboat_fuel_used[t_id] += t_travel * tug_beta[t_id] * tug_hp[t_id]
                # Service Fuel
                tugboat_fuel_used[t_id] += task_service_time[task-1] * tug_alpha[t_id] * tug_hp[t_id]
                prev_loc = task
            
            last_task = route[-1]
            tugboat_locs[t_id] = last_task
            tugboat_times[t_id] = sol.task_start_times[last_task] + task_service_time[last_task-1]

    # 3. Sort tasks by urgency (Window end and HP demand)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_min_hp[x-1]))

    for task_id in uncompleted:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        
        candidates = []
        for t_id in range(num_tugboats):
            b_origin = tug_base[t_id]
            b_dest = num_tasks + abs(b_origin)
            
            # Constraint: Base Capacity (only if tugboat is starting its first task)
            if not sol.routes[t_id]:
                if base_usage[b_origin] >= base_caps[abs(b_origin)-1]:
                    continue
            
            # Calculate arrival and fuel
            loc = tugboat_locs[t_id]
            t_travel = time_matrix.get(f"{loc}_{task_id}", 1e6)
            arrival = max(tugboat_times[t_id] + t_travel, task_tw_lower[idx])
            
            # Constraint: Time Window
            if arrival > task_tw_upper[idx]:
                continue
                
            # Constraint: Return to Base feasibility
            t_return = time_matrix.get(f"{task_id}_{b_dest}", 1e6)
            if arrival + task_service_time[idx] + t_return > planning_horizon:
                continue
            
            # Constraint: Fuel Capacity
            fuel_travel = t_travel * tug_beta[t_id] * tug_hp[t_id]
            fuel_service = task_service_time[idx] * tug_alpha[t_id] * tug_hp[t_id]
            fuel_return = t_return * tug_beta[t_id] * tug_hp[t_id]
            
            if tugboat_fuel_used[t_id] + fuel_travel + fuel_service + fuel_return > tug_fuel_cap[t_id]:
                continue
                
            candidates.append({
                'id': t_id,
                'arrival': arrival,
                'hp': tug_hp[t_id]
            })
            
        # Sort by earliest arrival, then by HP (efficiency)
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            if current_hp >= min_hp_req or len(selected_tugs) >= max_tugs:
                break
        
        # 4. Final Validation for this task selection
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs:
            # Re-verify latest arrival doesn't push start time past window
            start_time = max(latest_arrival, task_tw_lower[idx])
            if start_time <= task_tw_upper[idx]:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=start_time
                ), algorithm_data

    return None, algorithm_data
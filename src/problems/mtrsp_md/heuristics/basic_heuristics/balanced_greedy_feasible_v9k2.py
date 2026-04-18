import math
from typing import List, Dict, Union, Tuple

def balanced_greedy_feasible_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Feasibility-first greedy heuristic for MTRSP-MB.
    
    Fixes:
    1. Mandatory Return-to-Base: Checks if tugboat can return to its specific base destination node 
       within the planning horizon after serving the task.
    2. Accurate Fuel Calculation: Includes transit-to-task, service, and transit-to-base fuel.
    3. Precise Base Capacity: Correctly tracks base departures (delta_b).
    4. Node Mapping: Correctly identifies base origin (negative) and destination (n+k) nodes.
    """
    
    # Extract problem parameters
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
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 1. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by priority: Earliest deadline first
    uncompleted_tasks.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))

    # 2. Track current status of tugboats (State Reconstruction)
    tugboat_end_time = [0.0] * num_tugboats
    tugboat_last_node = [0] * num_tugboats 
    tugboat_fuel_used = [0.0] * num_tugboats
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        route = current_sol.routes[k]
        
        if not route:
            tugboat_last_node[k] = home_base
            tugboat_end_time[k] = 0.0
            tugboat_fuel_used[k] = 0.0
        else:
            base_usage[home_base] += 1
            curr_node = home_base
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task in route:
                # Travel to task
                travel_key = f"{curr_node}_{task}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_time = max(curr_time + t_travel, task_tw_lower[task-1])
                curr_fuel += t_travel * tug_beta[k] * tug_hp[k]
                # Service task
                curr_fuel += task_service_time[task-1] * tug_alpha[k] * tug_hp[k]
                curr_time += task_service_time[task-1]
                curr_node = task
            
            tugboat_last_node[k] = curr_node
            tugboat_end_time[k] = curr_time
            tugboat_fuel_used[k] = curr_fuel

    # 3. Search for the first feasible task-tugboat group
    from .operators import AppendTaskOperator # Import inside to ensure context
    
    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        candidates = []
        
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            base_idx = abs(home_base) - 1
            
            # Constraint: Base Capacity
            if not current_sol.routes[k] and base_usage[home_base] >= base_capacity[base_idx]:
                continue
            
            # Timing Check
            prev_node = tugboat_last_node[k]
            to_task_key = f"{prev_node}_{task_id}"
            if to_task_key not in time_matrix: continue
            
            arrival_at_task = tugboat_end_time[k] + time_matrix[to_task_key]
            start_time = max(arrival_at_task, task_tw_lower[task_id-1])
            
            if start_time > task_tw_upper[task_id-1]:
                continue
            
            finish_time = start_time + task_service_time[task_id-1]
            
            # Constraint: Return to Home Base (Destination node: n - b)
            dest_node = num_tasks + abs(home_base)
            back_home_key = f"{task_id}_{dest_node}"
            if back_home_key not in time_matrix: continue
            
            return_home_time = finish_time + time_matrix[back_home_key]
            if return_home_time > planning_horizon:
                continue
                
            # Fuel Check
            fuel_to_task = time_matrix[to_task_key] * tug_beta[k] * tug_hp[k]
            fuel_service = task_service_time[task_id-1] * tug_alpha[k] * tug_hp[k]
            fuel_back_home = time_matrix[back_home_key] * tug_beta[k] * tug_hp[k]
            total_projected_fuel = tugboat_fuel_used[k] + fuel_to_task + fuel_service + fuel_back_home
            
            if total_projected_fuel > tug_fuel_cap[k]:
                continue
            
            candidates.append({
                'id': k,
                'start_time': start_time,
                'hp': tug_hp[k]
            })
            
        # Try to satisfy task requirements with best candidates
        if not candidates: continue
        
        # Sort candidates by start time (minimize delay)
        candidates.sort(key=lambda x: x['start_time'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Final feasibility verification for the collaborative group
        if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
            # Must re-check return home for all selected tugs with the potentially delayed latest_start
            all_can_return = True
            for tug_id in selected_tugs:
                home_base = tug_base_map[tug_id]
                dest_node = num_tasks + abs(home_base)
                finish_time = latest_start + task_service_time[task_id-1]
                if (finish_time + time_matrix[f"{task_id}_{dest_node}"]) > planning_horizon:
                    all_can_return = False
                    break
            
            if all_can_return:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                ), algorithm_data

    return None, algorithm_data
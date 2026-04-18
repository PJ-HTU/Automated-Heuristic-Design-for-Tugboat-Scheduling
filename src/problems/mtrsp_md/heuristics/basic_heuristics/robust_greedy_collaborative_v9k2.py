import math
from typing import List, Dict, Union, Tuple

def robust_greedy_collaborative_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Greedy Heuristic for MTRSP-MB.
    Fixes feasibility issues by explicitly checking Base Capacity, Fuel Limits, 
    and Planning Horizon (including the return trip).
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Pre-calculate Base Usage (Constraint C7/C8)
    base_usage = {} # mapping base_id (negative) to count
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_id = tug_base_map[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 3. Identify candidate tasks
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by tightness (earliest start + duration)
    uncompleted_tasks.sort(key=lambda x: (task_tw_lower[x-1], task_tw_upper[x-1]))

    # 4. Evaluation Loop
    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        t_duration = task_service_time[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            dest_node = num_tasks + abs(home_base)
            route = current_sol.routes[k]
            
            # --- Constraint C7/C8: Base Capacity ---
            # If boat not used yet, check if base has room
            if not route:
                if base_usage.get(home_base, 0) >= base_capacity[abs(home_base)-1]:
                    continue
            
            # --- Calculate Current State (Time & Fuel) ---
            curr_time = 0.0
            curr_fuel = 0.0
            last_node = home_base
            
            # Re-calculate accumulated fuel for existing route
            temp_node = home_base
            for r_task in route:
                # Travel to task
                travel_time = time_matrix.get(f"{temp_node}_{r_task}", 1e6)
                curr_fuel += travel_time * tug_beta[k] * tugboat_hp[k]
                curr_time = max(curr_time + travel_time, task_tw_lower[r_task-1])
                # Serve task
                curr_fuel += task_service_time[r_task-1] * tug_alpha[k] * tugboat_hp[k]
                curr_time += task_service_time[r_task-1]
                temp_node = r_task
            last_node = temp_node

            # --- Evaluate adding new task_id ---
            to_task_time = time_matrix.get(f"{last_node}_{task_id}", 1e6)
            arrival_at_task = curr_time + to_task_time
            start_time = max(arrival_at_task, task_tw_lower[task_id-1])
            
            # Time Window Check
            if start_time > task_tw_upper[task_id-1]:
                continue
                
            # Finish Time + Return to Base Check (Constraint C11/C4)
            finish_time = start_time + t_duration
            return_time = time_matrix.get(f"{task_id}_{dest_node}", 1e6)
            if finish_time + return_time > planning_horizon:
                continue
                
            # Fuel Check (Constraint C14)
            fuel_to_task = to_task_time * tug_beta[k] * tugboat_hp[k]
            fuel_service = t_duration * tug_alpha[k] * tugboat_hp[k]
            fuel_return = return_time * tug_beta[k] * tugboat_hp[k]
            
            if curr_fuel + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'hp': tugboat_hp[k],
                'earliest_start': start_time,
                'cost': fuel_to_task + fuel_service # Marginal fuel cost
            })
            
        # 5. Form Collaborative Group
        if not candidates:
            continue
            
        # Prioritize tugboats that can start earliest and consume less fuel
        candidates.sort(key=lambda x: (x['earliest_start'], x['cost']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        max_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            max_start = max(max_start, cand['earliest_start'])
            
            if accumulated_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final check: Does max_start still allow return for all selected?
                    feasible_all = True
                    for tug_idx in selected_tugs:
                        h_base = tug_base_map[tug_idx]
                        d_node = num_tasks + abs(h_base)
                        ret_t = time_matrix.get(f"{task_id}_{d_node}", 1e6)
                        if max_start + t_duration + ret_t > planning_horizon:
                            feasible_all = False
                            break
                    
                    if feasible_all:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=max_start
                        ), algorithm_data
                break # Cannot satisfy HP with this set or too many tugs

    return None, algorithm_data
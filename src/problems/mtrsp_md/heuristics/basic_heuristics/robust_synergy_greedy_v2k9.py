import math
from typing import List, Dict, Union, Tuple

def robust_synergy_greedy_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved greedy heuristic with strict feasibility checks for MTRSP-MB.
    Ensures base capacity, cumulative fuel, and return-to-base constraints are met.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Track current resource consumption for feasibility
    # Track base usage (number of tugboats dispatched)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            base_usage[tug_base_map[k]] += 1

    # Track tugboat state: current time, current node, and cumulative fuel used
    tug_times = [0.0] * num_tugboats
    tug_nodes = [0] * num_tugboats
    tug_fuel_spent = [0.0] * num_tugboats

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        b_id = tug_base_map[k]
        if not route:
            tug_nodes[k] = b_id
            tug_times[k] = 0.0
            tug_fuel_spent[k] = 0.0
        else:
            # Reconstruct state by traversing the route
            curr = b_id
            curr_time = 0.0
            fuel = 0.0
            for task_id in route:
                t_idx = task_id - 1
                travel_key = f"{curr}_{task_id}"
                t_travel = time_matrix.get(travel_key, 1e6)
                
                # Arrival and start time logic
                arrival = curr_time + t_travel
                start = max(arrival, task_tw_lower[t_idx])
                
                # Fuel: Travel to task + Service
                fuel += t_travel * beta[k] * tug_hp[k]
                fuel += task_duration[t_idx] * alpha[k] * tug_hp[k]
                
                curr = task_id
                curr_time = start + task_duration[t_idx]
            
            tug_nodes[k] = curr
            tug_times[k] = curr_time
            tug_fuel_spent[k] = fuel

    # 3. Identify and prioritize uncompleted tasks
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # Priority: High HP demand first, then earliest time window
    uncompleted.sort(key=lambda x: (-task_min_hp[x-1], task_tw_lower[x-1]))

    # 4. Greedy Selection with strict feasibility
    for task_id in uncompleted:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            b_id = tug_base_map[k]
            
            # (C7/C8) Check base capacity if this is the tugboat's first task
            is_first_task = (len(current_sol.routes[k]) == 0)
            if is_first_task and base_usage[b_id] >= base_capacity[abs(b_id)-1]:
                continue
                
            # (C12/C13) Time Propagation
            curr_node = tug_nodes[k]
            travel_key = f"{curr_node}_{task_id}"
            t_travel = time_matrix.get(travel_key, 1e6)
            arrival_time = max(task_tw_lower[t_idx], tug_times[k] + t_travel)
            
            # Check time window and planning horizon
            if arrival_time > task_tw_upper[t_idx] or arrival_time + task_duration[t_idx] > planning_horizon:
                continue
                
            # (C14) Fuel and (C4) Return-to-base check
            # Every task addition must leave enough fuel/time to return home
            return_node = num_tasks + abs(b_id)
            return_key = f"{task_id}_{return_node}"
            t_return = time_matrix.get(return_key, 1e6)
            
            fuel_needed = (t_travel * beta[k] * tug_hp[k]) + \
                          (task_duration[t_idx] * alpha[k] * tug_hp[k]) + \
                          (t_return * beta[k] * tug_hp[k])
            
            if tug_fuel_spent[k] + fuel_needed > fuel_cap[k]:
                continue
            
            if arrival_time + task_duration[t_idx] + t_return > planning_horizon:
                continue

            # If all checks pass, consider as candidate
            candidates.append({
                'id': k,
                'arrival': arrival_time,
                'cost': (t_travel * beta[k] * tug_hp[k]) + (task_duration[t_idx] * alpha[k] * tug_hp[k]),
                'hp': tug_hp[k]
            })
            
        if not candidates:
            continue
            
        # Group selection: prioritize earliest arrival to minimize idle time
        candidates.sort(key=lambda x: (x['arrival'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['arrival'])
            
            if current_hp >= min_hp_req:
                break
        
        # Final validation of the group
        if current_hp >= min_hp_req and len(selected_tugs) <= max_vessels:
            # Double check that the latest_start doesn't push any tugboat over its TW or fuel
            feasible_group = True
            for k_id in selected_tugs:
                # Re-check fuel and time with the synchronized latest_start
                b_id = tug_base_map[k_id]
                return_node = num_tasks + abs(b_id)
                t_return = time_matrix.get(f"{task_id}_{return_node}", 1e6)
                if latest_start + task_duration[t_idx] + t_return > planning_horizon:
                    feasible_group = False
                    break
            
            if feasible_group:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                ), algorithm_data

    return None, algorithm_data
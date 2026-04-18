import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_greedy_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic for MTRSP-MB that ensures feasibility by strictly 
    checking fuel capacity, base capacity, time windows, and multi-tug synchronization.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_capacity = problem_state['base_capacity']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Rank tasks by "Tightness-Power" priority
    def task_priority(t_id):
        idx = t_id - 1
        # Priority: Earliest deadline, then highest horsepower requirement
        return (tw_upper[idx], -task_min_hp[idx])

    uncompleted_tasks.sort(key=task_priority)

    # 4. Calculate current state of tugboats precisely
    # We must track fuel used and base usage to satisfy C7, C8, and C14
    tug_time = [0.0] * num_tugboats
    tug_loc = [0] * num_tugboats
    tug_fuel_consumed = [0.0] * num_tugboats
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base_map[k]
        
        if not route:
            tug_loc[k] = home_base
            tug_time[k] = 0.0
            tug_fuel_consumed[k] = 0.0
        else:
            base_usage[home_base] += 1
            # Start from base
            curr_loc = home_base
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task_id in route:
                # Travel to task
                travel_key = f"{curr_loc}_{task_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                arrival = curr_time + t_travel
                start = max(arrival, tw_lower[task_id-1])
                
                # Update fuel: travel + service
                curr_fuel += t_travel * beta[k] * tug_hp[k]
                curr_fuel += service_time[task_id-1] * alpha[k] * tug_hp[k]
                
                curr_time = start + service_time[task_id-1]
                curr_loc = task_id
            
            tug_loc[k] = curr_loc
            tug_time[k] = curr_time
            tug_fuel_consumed[k] = curr_fuel

    # 5. Iterative Assignment
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            
            # Check Base Departure Capacity (C7) if tugboat is currently at base
            if tug_loc[k] == home_base:
                if base_usage[home_base] >= base_capacity[abs(home_base)-1]:
                    continue
            
            # Calculate arrival and start time at new task
            travel_key = f"{tug_loc[k]}_{task_id}"
            t_travel = time_matrix.get(travel_key, 999999.0)
            arrival_at_task = tug_time[k] + t_travel
            
            # Earliest possible start for this specific tugboat
            earliest_k_start = max(arrival_at_task, tw_lower[t_idx])
            
            if earliest_k_start > tw_upper[t_idx]:
                continue
            
            # Check fuel feasibility including Return to Origin (C14 & C4)
            # Fuel = (Current consumed) + (Travel to task) + (Service) + (Travel to home base)
            fuel_to_task = t_travel * beta[k] * tug_hp[k]
            fuel_service = service_time[t_idx] * alpha[k] * tug_hp[k]
            
            # Return node for base b is n + abs(b)
            return_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{return_node}"
            t_return = time_matrix.get(return_key, 999999.0)
            fuel_return = t_return * beta[k] * tug_hp[k]
            
            total_fuel_projected = tug_fuel_consumed[k] + fuel_to_task + fuel_service + fuel_return
            
            if total_fuel_projected <= fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'earliest_start': earliest_k_start,
                    'hp': tug_hp[k],
                    'fuel_inc': fuel_to_task + fuel_service
                })
        
        # Sort candidates by earliest arrival to minimize wait time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        selected_tugs = []
        current_hp = 0.0
        global_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            global_start_time = max(global_start_time, cand['earliest_start'])
            
            # Check if requirements met
            if current_hp >= min_hp_req:
                if len(selected_tugs) <= max_vessels:
                    # Final feasibility check: can all selected start by the deadline?
                    if global_start_time <= tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=global_start_time
                        ), algorithm_data
                break # Move to next task if horsepower met but vessel count exceeded
            
            if len(selected_tugs) >= max_vessels:
                break # Cannot add more tugs to this task

    return None, algorithm_data
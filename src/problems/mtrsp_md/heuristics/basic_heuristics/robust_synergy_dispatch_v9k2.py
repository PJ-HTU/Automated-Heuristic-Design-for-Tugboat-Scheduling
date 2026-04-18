import random
import math
from typing import List, Dict, Union, Tuple

def robust_synergy_dispatch_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust heuristic that fixes feasibility issues by implementing rigorous 
    checks for fuel capacity, base capacity, and return-to-base timing.
    """
    
    # 1. Extract problem state
    ps = problem_state
    num_tasks = ps['num_tasks']
    num_tugboats = ps['num_tugboats']
    num_bases = ps['num_bases']
    current_sol = ps['current_solution']
    time_matrix = ps['time_matrix']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Sort tasks by urgency (lower bound) and then by resource intensity
    unserved_tasks.sort(key=lambda x: (ps['task_time_window_lower'][x-1], ps['task_min_horsepower'][x-1]))

    # 3. Track current resource usage to prevent constraint violations
    tug_available_time = [0.0] * num_tugboats
    tug_current_loc = [0] * num_tugboats
    tug_fuel_used = [0.0] * num_tugboats
    base_departure_count = {b: 0 for b in range(-1, -num_bases - 1, -1)}

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = ps['tugboat_base_assignment'][k]
        hp_k = ps['tugboat_horsepower'][k]
        alpha_k = ps['tugboat_alpha'][k]
        beta_k = ps['tugboat_beta'][k]
        
        if not route:
            tug_current_loc[k] = home_base
            tug_available_time[k] = 0.0
            tug_fuel_used[k] = 0.0
        else:
            base_departure_count[home_base] += 1
            curr_node = home_base
            curr_time = 0.0
            total_fuel = 0.0
            
            for task_id in route:
                # Travel to task
                travel_key = f"{curr_node}_{task_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                total_fuel += t_travel * beta_k * hp_k
                
                # Perform task
                start_t = current_sol.task_start_times[task_id]
                duration = ps['task_service_time'][task_id-1]
                total_fuel += duration * alpha_k * hp_k
                
                curr_node = task_id
                curr_time = start_t + duration
            
            tug_current_loc[k] = curr_node
            tug_available_time[k] = curr_time
            tug_fuel_used[k] = total_fuel

    # 4. Search for feasible task assignment
    for task_id in unserved_tasks:
        min_hp_req = ps['task_min_horsepower'][task_id-1]
        max_tugs_req = ps['task_max_tugs'][task_id-1]
        t_tw_low = ps['task_time_window_lower'][task_id-1]
        t_tw_high = ps['task_time_window_upper'][task_id-1]
        t_dur = ps['task_service_time'][task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = ps['tugboat_base_assignment'][k]
            # C7: Base Capacity Check (only if tugboat is starting fresh)
            if not current_sol.routes[k] and base_departure_count[home_base] >= ps['base_capacity'][abs(home_base)-1]:
                continue
            
            loc_i = tug_current_loc[k]
            hp_k = ps['tugboat_horsepower'][k]
            
            # Time Propagation
            t_travel = time_matrix.get(f"{loc_i}_{task_id}", 1e6)
            arrival_time = tug_available_time[k] + t_travel
            
            if arrival_time > t_tw_high:
                continue
                
            # C11 & C14: Future Return Feasibility (Look-ahead)
            # Must be able to return to home base (node: num_tasks + abs(home_base))
            dest_node = num_tasks + abs(home_base)
            t_return = time_matrix.get(f"{task_id}_{dest_node}", 1e6)
            
            earliest_finish = max(arrival_time, t_tw_low) + t_dur
            if earliest_finish + t_return > ps['planning_horizon']:
                continue
                
            # Fuel Check
            fuel_needed = (t_travel * ps['tugboat_beta'][k] * hp_k) + \
                          (t_dur * ps['tugboat_alpha'][k] * hp_k) + \
                          (t_return * ps['tugboat_beta'][k] * hp_k)
            
            if tug_fuel_used[k] + fuel_needed > ps['tugboat_fuel_capacity'][k]:
                continue
                
            candidates.append({
                'id': k,
                'hp': hp_k,
                'arrival': arrival_time,
                'score': t_travel # Prioritize proximity
            })
            
        if not candidates:
            continue
            
        # Try to satisfy HP requirement with best candidates
        candidates.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arr = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arr = max(latest_arr, cand['arrival'])
            if current_hp >= min_hp_req or len(selected_tugs) >= max_tugs_req:
                break
        
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
            return AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=max(latest_arr, t_tw_low)
            ), algorithm_data

    return None, algorithm_data
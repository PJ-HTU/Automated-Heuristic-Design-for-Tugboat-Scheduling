import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_matching_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic with strict feasibility checks for MTRSP-MB.
    Fixes return-to-base, base capacity, and fuel capacity violations.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_fuel_cap = problem_state['tugboat_fuel_capacity']
    tg_alpha = problem_state['tugboat_alpha']
    tg_beta = problem_state['tugboat_beta']
    tg_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify completed tasks and current resource usage
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(num_tasks) if (t + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Calculate Tugboat States and Base Usage
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tg_base_map[i] for i in range(num_tugboats)]
    tugboat_fuel_used = [0.0] * num_tugboats
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}
    
    for i in range(num_tugboats):
        route = current_sol.routes[i]
        home_base = tg_base_map[i]
        if route:
            base_usage[home_base] += 1
            prev_loc = home_base
            for task_id in route:
                t_idx = task_id - 1
                # Transit fuel
                transit_key = f"{prev_loc}_{task_id}"
                travel_t = time_matrix.get(transit_key, 0.0)
                tugboat_fuel_used[i] += travel_t * tg_beta[i] * tg_hp[i]
                
                # Service fuel
                tugboat_fuel_used[i] += service_time[t_idx] * tg_alpha[i] * tg_hp[i]
                
                start_t = current_sol.task_start_times[task_id]
                tugboat_times[i] = start_t + service_time[t_idx]
                tugboat_locs[i] = task_id
                prev_loc = task_id

    # 3. Task Selection: Priority = urgency * sqrt(HP)
    task_priorities = []
    for t_idx in uncompleted_tasks:
        t_id = t_idx + 1
        urgency = 1.0 / (tw_upper[t_idx] - tw_lower[t_idx] + 0.5)
        power_need = task_min_hp[t_idx]
        score = urgency * (power_need ** 0.5)
        task_priorities.append((score, t_id))
    
    task_priorities.sort(key=lambda x: x[0], reverse=True)

    # 4. Search for a feasible assignment
    for _, target_task_id in task_priorities:
        t_idx = target_task_id - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tg_base_map[k]
            dest_node = num_tasks + abs(home_base)
            
            # Check Base Capacity if this is the first task for the tugboat
            if not current_sol.routes[k] and base_usage[home_base] >= base_capacity[abs(home_base)-1]:
                continue

            # Check Time and Connectivity
            loc_from = tugboat_locs[k]
            key_to_task = f"{loc_from}_{target_task_id}"
            key_to_base = f"{target_task_id}_{dest_node}"
            
            if key_to_task not in time_matrix or key_to_base not in time_matrix:
                continue
            
            travel_to = time_matrix[key_to_task]
            travel_back = time_matrix[key_to_base]
            arrival_t = tugboat_times[k] + travel_to
            
            # Feasibility: Must arrive before TW upper
            if arrival_t > tw_upper[t_idx]:
                continue
            
            start_t = max(arrival_t, tw_lower[t_idx])
            finish_t = start_t + service_time[t_idx]
            
            # Feasibility: Must return to base within planning horizon
            if finish_t + travel_back > planning_horizon:
                continue
                
            # Fuel Check: Current + Travel To + Service + Travel Back
            fuel_needed = (travel_to * tg_beta[k] * tg_hp[k]) + \
                          (service_time[t_idx] * tg_alpha[k] * tg_hp[k]) + \
                          (travel_back * tg_beta[k] * tg_hp[k])
            
            if tugboat_fuel_used[k] + fuel_needed > tg_fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'earliest_start': start_t,
                'hp': tg_hp[k],
                'cost': travel_to # Greedy by travel distance
            })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival then efficiency
        candidates.sort(key=lambda x: (x['earliest_start'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        shared_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            shared_start_time = max(shared_start_time, cand['earliest_start'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Final validation of the group
        if current_hp >= required_hp and len(selected_tugs) <= max_vessels:
            # Ensure the synchronized start time doesn't push anyone past tw_upper
            is_group_feasible = True
            for tug_id in selected_tugs:
                loc_f = tugboat_locs[tug_id]
                arr_t = tugboat_times[tug_id] + time_matrix[f"{loc_f}_{target_task_id}"]
                if shared_start_time > tw_upper[t_idx] or arr_t > tw_upper[t_idx]:
                    is_group_feasible = False
                    break
            
            if is_group_feasible:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task_id,
                    start_time=shared_start_time
                ), algorithm_data

    return None, algorithm_data
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_bottleneck_collaborative_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic focusing on strict feasibility for MTRSP-MB.
    
    Fixes:
    - Accurate fuel consumption tracking (service + transit).
    - Base capacity constraint validation (delta_b).
    - Planning horizon and return-to-base timing.
    - Synchronized start times for collaborative tasks.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Current Tugboat States & Base Usage
    tug_available_time = [0.0] * num_tugboats
    tug_current_loc = [0] * num_tugboats
    tug_fuel_spent = [0.0] * num_tugboats
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        route = solution.routes[k]
        b_id = tug_base[k]
        tug_current_loc[k] = b_id
        
        if not route:
            continue
            
        base_usage[b_id] += 1
        curr_time = 0.0
        curr_fuel = 0.0
        prev_node = b_id
        
        for t_id in route:
            idx = t_id - 1
            # Transit
            t_key = f"{prev_node}_{t_id}"
            t_time = time_matrix.get(t_key, 0.0)
            arrival = curr_time + t_time
            start = max(arrival, tw_lower[idx])
            
            # Fuel: Transit + Service
            curr_fuel += (t_time * beta[k] * tug_hp[k]) + (duration[idx] * alpha[k] * tug_hp[k])
            curr_time = start + duration[idx]
            prev_node = t_id
            
        tug_available_time[k] = curr_time
        tug_current_loc[k] = prev_node
        tug_fuel_spent[k] = curr_fuel

    # 4. Task Scoring (Bottleneck Priority)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        # Priority to high HP and tight windows
        tw_width = max(0.1, tw_upper[idx] - tw_lower[idx])
        hp_req = task_min_hp[idx]
        score = (hp_req * 10.0) + (1.0 / tw_width * 5.0)
        task_scores.append((score, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)

    # 5. Feasible Assignment Search
    for _, task_id in task_scores:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            b_id = tug_base[k]
            
            # Constraint: Base Capacity (only if tugboat is starting its first task)
            if not solution.routes[k] and base_usage[b_id] >= base_cap[abs(b_id)-1]:
                continue
            
            # Calculate Arrival and Potential Start
            travel_key = f"{tug_current_loc[k]}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            arrival_time = tug_available_time[k] + travel_time
            
            if arrival_time > tw_upper[t_idx]:
                continue
            
            # Predict Fuel for this task + return to base
            service_fuel = duration[t_idx] * alpha[k] * tug_hp[k]
            transit_to_fuel = travel_time * beta[k] * tug_hp[k]
            
            # Return to base node: num_tasks + abs(b_id)
            return_node = num_tasks + abs(b_id)
            return_key = f"{task_id}_{return_node}"
            return_time = time_matrix.get(return_key, 999.0)
            return_fuel = return_time * beta[k] * tug_hp[k]
            
            total_predicted_fuel = tug_fuel_spent[k] + transit_to_fuel + service_fuel + return_fuel
            
            if total_predicted_fuel <= fuel_cap[k]:
                # Check if return trip fits in planning horizon
                if max(arrival_time, tw_lower[t_idx]) + duration[t_idx] + return_time <= planning_horizon:
                    candidates.append({
                        'id': k,
                        'hp': tug_hp[k],
                        'earliest_start': max(arrival_time, tw_lower[t_idx]),
                        'travel_time': travel_time
                    })
        
        if not candidates:
            continue
            
        # Try to build a collaborative team
        # Sort candidates by earliest start time to minimize delay
        candidates.sort(key=lambda x: x['earliest_start'])
        
        selected_ids = []
        current_hp = 0.0
        
        for cand in candidates:
            selected_ids.append(cand['id'])
            current_hp += cand['hp']
            
            # Check if we met HP requirements
            if current_hp >= req_hp:
                if len(selected_ids) <= max_tugs:
                    # Final check: Synchronized start time
                    # All tugs must start at the same time (max of all earliest starts)
                    final_start_time = max(candidates[i]['earliest_start'] for i in range(len(selected_ids)))
                    
                    # Ensure this synchronized time doesn't violate the task's upper window
                    if final_start_time <= tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=task_id,
                            start_time=final_start_time
                        ), algorithm_data
                break # Cannot add more tugs or failed constraints
            
            if len(selected_ids) >= max_tugs:
                break

    return None, algorithm_data
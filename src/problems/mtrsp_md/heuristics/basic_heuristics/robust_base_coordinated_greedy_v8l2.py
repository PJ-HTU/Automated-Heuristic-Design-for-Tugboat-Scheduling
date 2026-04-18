import math
from typing import List, Dict, Union, Tuple

def robust_base_coordinated_greedy_v8l2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic for MTRSP-MB that ensures feasibility by strictly 
    tracking base capacity, cumulative fuel consumption, and time-window constraints.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment'] # 0-indexed in problem_state usually, but model says -1 to -p
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_caps = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']

    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks (Task IDs are 1-indexed)
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Accurate State Tracking
    # We need to know exactly where each tugboat is and how much fuel/time it has used
    tug_current_time = [0.0] * num_tugboats
    tug_current_loc = [0] * num_tugboats 
    tug_cumulative_fuel = [0.0] * num_tugboats
    base_dispatch_count = {} # base_id -> count

    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        route = current_sol.routes[k]
        
        if not route:
            tug_current_loc[k] = base_id
            tug_current_time[k] = 0.0
            tug_cumulative_fuel[k] = 0.0
        else:
            # Track dispatch from base
            base_dispatch_count[base_id] = base_dispatch_count.get(base_id, 0) + 1
            
            curr_loc = base_id
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task_id in route:
                # Travel to task
                travel_key = f"{curr_loc}_{task_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += beta[k] * tug_hp[k] * t_travel
                
                # Start task
                start_t = current_sol.task_start_times[task_id]
                curr_time = start_t + service_times[task_id-1]
                curr_fuel += alpha[k] * tug_hp[k] * service_times[task_id-1]
                curr_loc = task_id
            
            tug_current_loc[k] = curr_loc
            tug_current_time[k] = curr_time
            tug_cumulative_fuel[k] = curr_fuel

    # 4. Evaluate Candidates for each uncompleted task
    task_candidates = []
    
    for t_id in uncompleted_tasks:
        t_idx = t_id - 1
        potential_tugs = []
        
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            
            # Check Base Capacity (C7) if this is the first task for the tugboat
            if not current_sol.routes[k]:
                # base_id is negative (e.g., -1). base_caps is usually 0-indexed list.
                base_idx = abs(base_id) - 1
                if base_dispatch_count.get(base_id, 0) >= base_caps[base_idx]:
                    continue
            
            # Calculate arrival and fuel
            loc_from = tug_current_loc[k]
            travel_key = f"{loc_from}_{t_id}"
            t_travel = time_matrix.get(travel_key, 1e6)
            
            arrival_time = max(tug_current_time[k] + t_travel, tw_lower[t_idx])
            
            # Constraint: Time Window (C10)
            if arrival_time > tw_upper[t_idx]:
                continue
            
            # Constraint: Fuel Capacity (C14) including return trip
            # return node for base b is num_tasks + abs(b)
            return_node = num_tasks + abs(base_id)
            return_key = f"{t_id}_{return_node}"
            t_return = time_matrix.get(return_key, 1e6)
            
            transit_fuel = beta[k] * tug_hp[k] * t_travel
            service_fuel = alpha[k] * tug_hp[k] * service_times[t_idx]
            return_fuel = beta[k] * tug_hp[k] * t_return
            
            total_projected_fuel = tug_cumulative_fuel[k] + transit_fuel + service_fuel + return_fuel
            
            # Constraint: Planning Horizon (C11)
            if arrival_time + service_times[t_idx] + t_return > planning_horizon:
                continue
                
            if total_projected_fuel <= fuel_cap[k]:
                potential_tugs.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'cost': transit_fuel + service_fuel
                })
        
        if not potential_tugs:
            continue
            
        # Sort tugs by arrival time to minimize start time
        potential_tugs.sort(key=lambda x: x['arrival'])
        
        selected_k = []
        current_hp = 0.0
        max_arr = 0.0
        
        for p in potential_tugs:
            selected_k.append(p['id'])
            current_hp += p['hp']
            max_arr = max(max_arr, p['arrival'])
            
            # Stop if we satisfy HP (C2) and haven't exceeded Max Tugs (C1)
            if current_hp >= task_min_hp[t_idx]:
                if len(selected_k) <= task_max_tugs[t_idx]:
                    # Feasible assignment found
                    # Score: Priority to tasks with tightest slack
                    slack = tw_upper[t_idx] - max_arr
                    score = max_arr - (slack * 2.0) 
                    task_candidates.append((score, t_id, selected_k, max_arr))
                break
                
    if not task_candidates:
        return None, algorithm_data

    # 5. Execute best candidate
    task_candidates.sort()
    _, best_task_id, best_tugs, start_time = task_candidates[0]

    from __main__ import AppendTaskOperator
    operator = AppendTaskOperator(
        tugboat_ids=best_tugs,
        task_id=best_task_id,
        start_time=start_time
    )

    return operator, algorithm_data
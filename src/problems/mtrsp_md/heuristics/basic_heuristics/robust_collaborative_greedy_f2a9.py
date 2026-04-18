import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Collaborative Greedy Heuristic.
    Fixes feasibility issues by explicitly checking:
    1. Base Dispatch Capacity
    2. Fuel Capacity (including return trip)
    3. Planning Horizon (including return trip)
    4. Task Time Windows
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Track Base Usage for Capacity Constraint (C7)
    base_dispatch_count = {} # base_id -> count
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_id = tug_base_map[k]
            base_dispatch_count[b_id] = base_dispatch_count.get(b_id, 0) + 1

    # 3. Identify Uncompleted Tasks and Priority
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Priority: Earlier time windows and higher HP requirements first
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        # Weighting: favor earlier start times and tighter windows
        score = task_tw_lower[idx] * 0.8 + task_tw_upper[idx] * 0.2
        task_scores.append((t_id, score))
    task_scores.sort(key=lambda x: x[1])

    # 4. Search for a feasible assignment
    for target_task, _ in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidates = []
        
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            route = current_sol.routes[k]
            
            # Constraint C7: Base Capacity (if tugboat is not yet used)
            if not route:
                current_usage = base_dispatch_count.get(home_base, 0)
                if current_usage >= base_capacity[abs(home_base) - 1]:
                    continue

            # Determine Current State (Location, Time, Fuel Consumed)
            curr_time = 0.0
            curr_loc = home_base
            fuel_used = 0.0
            
            # Reconstruct current fuel and time for tugboat k
            temp_loc = home_base
            for task_id in route:
                # Travel to task
                move_time = time_matrix.get(f"{temp_loc}_{task_id}", 1e6)
                fuel_used += move_time * tug_beta[k] * tug_hp[k]
                # Start time is max of arrival or window
                s_time = max(curr_time + move_time, task_tw_lower[task_id-1])
                # Service
                fuel_used += task_duration[task_id-1] * tug_alpha[k] * tug_hp[k]
                curr_time = s_time + task_duration[task_id-1]
                temp_loc = task_id

            # Evaluate move to target_task
            travel_to_target = time_matrix.get(f"{temp_loc}_{target_task}", 1e6)
            arrival_at_target = curr_time + travel_to_target
            start_at_target = max(arrival_at_target, task_tw_lower[t_idx])
            
            # Constraint C10: Time Window
            if start_at_target > task_tw_upper[t_idx]:
                continue
                
            # Constraint C11 & C13: Planning Horizon and Return to Base
            finish_at_target = start_at_target + task_duration[t_idx]
            dest_node = num_tasks + abs(home_base)
            travel_back = time_matrix.get(f"{target_task}_{dest_node}", 1e6)
            
            if finish_at_target + travel_back > planning_horizon:
                continue
                
            # Constraint C14: Fuel Consumption (including service and return)
            fuel_to_target = travel_to_target * tug_beta[k] * tug_hp[k]
            fuel_service = task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_return = travel_back * tug_beta[k] * tug_hp[k]
            
            total_fuel_after = fuel_used + fuel_to_target + fuel_service + fuel_return
            if total_fuel_after > tug_fuel_cap[k]:
                continue
            
            # If all checks pass, k is a candidate
            candidates.append({
                'id': k,
                'start_time': start_at_target,
                'hp': tug_hp[k],
                'efficiency': travel_to_target # Prefer closer boats
            })
            
        # 5. Collaborative Selection
        if not candidates:
            continue
            
        # Sort candidates: prioritize those who can start earliest, then by travel efficiency
        candidates.sort(key=lambda x: (x['start_time'], x['efficiency']))
        
        selected_ids = []
        accumulated_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_ids.append(cand['id'])
            accumulated_hp += cand['hp']
            final_start_time = max(final_start_time, cand['start_time'])
            
            if accumulated_hp >= req_hp:
                if len(selected_ids) <= max_vessels:
                    # Final check: does the synchronized start time break the window for anyone?
                    # (Since we take the max of arrival times)
                    if final_start_time <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=target_task,
                            start_time=final_start_time
                        ), algorithm_data
                break # Cannot satisfy with more vessels or this task failed

    return None, algorithm_data
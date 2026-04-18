import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_robust_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic with robust feasibility checks for MTRSP-MB.
    Fixes: Base capacity tracking, Fuel capacity verification, and Return-to-base timing.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    t_window_low = problem_state['task_time_window_lower']
    t_window_up = problem_state['task_time_window_upper']
    t_service = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unscheduled Tasks
    scheduled_tasks = set(current_sol.task_tugboats.keys())
    unscheduled_tasks = [i for i in range(1, num_tasks + 1) if i not in scheduled_tasks]
    
    if not unscheduled_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Base Usage (Crucial for C7/C8)
    # Map base index (e.g., -1) to count of tugboats currently dispatched
    base_usage = {-(b+1): 0 for b in range(num_bases)}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            home_base = tug_base_map[k]
            base_usage[home_base] += 1

    # 4. Calculate Current Tugboat States (Routes, Time, Fuel)
    tug_states = []
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base_map[k]
        dest_node = num_tasks + abs(home_base)
        
        fuel_consumed = 0.0
        curr_time = 0.0
        curr_node = home_base
        
        # Reconstruct current path consumption
        for i, task_id in enumerate(route):
            # Travel to task
            travel_key = f"{curr_node}_{task_id}"
            t_travel = time_matrix.get(travel_key, 0.0)
            fuel_consumed += t_travel * tug_beta[k] * tug_hp[k]
            
            # Perform task
            start_t = current_sol.task_start_times[task_id]
            curr_time = start_t + t_service[task_id - 1]
            fuel_consumed += t_service[task_id - 1] * tug_alpha[k] * tug_hp[k]
            curr_node = task_id
            
        tug_states.append({
            'id': k,
            'last_node': curr_node,
            'avail_time': curr_time,
            'fuel_used': fuel_consumed,
            'home_base': home_base,
            'dest_node': dest_node
        })

    # 5. Score Tasks
    task_scores = []
    for t_id in unscheduled_tasks:
        idx = t_id - 1
        # Priority: Tight windows and high HP
        window_width = t_window_up[idx] - t_window_low[idx]
        hp_req = task_min_hp[idx]
        score = (hp_req * 0.1) - (window_width * 0.5) - (t_window_low[idx] * 0.01)
        task_scores.append((score, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)

    # 6. Greedy Assignment with Strict Feasibility
    for _, target_task in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        candidate_tugs = []
        for state in tug_states:
            k = state['id']
            # C7: Base Capacity Check (only if this is the first task for this tugboat)
            if state['last_node'] == state['home_base']:
                if base_usage[state['home_base']] >= base_cap[abs(state['home_base']) - 1]:
                    continue
            
            # Time Window Check
            travel_key = f"{state['last_node']}_{target_task}"
            t_travel = time_matrix.get(travel_key, 999.0)
            arrival_time = state['avail_time'] + t_travel
            
            if arrival_time > t_window_up[t_idx]:
                continue
            
            start_time = max(arrival_time, t_window_low[t_idx])
            end_time = start_time + t_service[t_idx]
            
            # C11: Planning Horizon Check
            if end_time > planning_horizon:
                continue
                
            # Fuel and Return-to-Base Check (C14)
            # Must be able to return to home base after this task
            return_key = f"{target_task}_{state['dest_node']}"
            t_return = time_matrix.get(return_key, 999.0)
            
            fuel_to_task = t_travel * tug_beta[k] * tug_hp[k]
            fuel_for_task = t_service[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_to_base = t_return * tug_beta[k] * tug_hp[k]
            
            total_fuel_after = state['fuel_used'] + fuel_to_task + fuel_for_task + fuel_to_base
            
            if total_fuel_after <= tug_fuel_cap[k] and (end_time + t_return) <= planning_horizon:
                candidate_tugs.append({
                    'id': k,
                    'ready': start_time,
                    'hp': tug_hp[k]
                })
        
        if not candidate_tugs:
            continue
            
        # Sort by ready time (efficiency) then by HP (save big tugs if possible)
        candidate_tugs.sort(key=lambda x: (x['ready'], -x['hp']))
        
        selected_ids = []
        accumulated_hp = 0.0
        sync_start_time = 0.0
        
        for tug_info in candidate_tugs:
            selected_ids.append(tug_info['id'])
            accumulated_hp += tug_info['hp']
            sync_start_time = max(sync_start_time, tug_info['ready'])
            
            if accumulated_hp >= req_hp:
                if len(selected_ids) <= max_tugs_allowed:
                    # Final re-check: synchronization might have pushed start_time past window_up
                    if sync_start_time <= t_window_up[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=target_task,
                            start_time=sync_start_time
                        ), algorithm_data
                break
                
    return None, algorithm_data
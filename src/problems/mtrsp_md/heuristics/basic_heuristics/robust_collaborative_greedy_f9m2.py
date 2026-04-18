import random
import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_f9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes feasibility.
    Fixes:
    1. Exact fuel tracking (travel + service + return-to-base).
    2. Correct base capacity (delta_b) validation.
    3. Precise time propagation including collaborative synchronization.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Precise Tugboat State Tracking
    # We need to know: current location, current time, and fuel consumed so far.
    tugboat_states = []
    base_usage = {b_idx: 0 for b_idx in range(1, num_bases + 1)}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base_idx = abs(tug_base_map[k])
        origin_node = -home_base_idx
        dest_node = num_tasks + home_base_idx
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = origin_node
        
        if route:
            base_usage[home_base_idx] += 1
            for i, task_id in enumerate(route):
                # Travel to task
                travel_key = f"{curr_node}_{task_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * beta[k] * tug_hp[k]
                
                # Service task
                s_time = current_sol.task_start_times[task_id]
                curr_time = s_time + service_times[task_id - 1]
                curr_fuel += service_times[task_id - 1] * alpha[k] * tug_hp[k]
                curr_node = task_id
        
        tugboat_states.append({
            'id': k,
            'node': curr_node,
            'time': curr_time,
            'fuel_spent': curr_fuel,
            'base_idx': home_base_idx,
            'dest_node': dest_node
        })

    # 3. Task Prioritization (Criticality: Tight TW and High HP)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        score = (hp_req / 1000.0) / (max(0.1, tw_width))
        task_scores.append((t_id, score))
    
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 4. Feasibility-First Assignment
    from .operators import AppendTaskOperator # Ensure operator is available

    for target_task, _ in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for state in tugboat_states:
            k = state['id']
            # Check if tugboat is new departure and base capacity
            if state['node'] < 0: # Still at base
                if base_usage[state['base_idx']] >= base_cap[state['base_idx'] - 1]:
                    continue
            
            # Travel time to task
            travel_key = f"{state['node']}_{target_task}"
            t_travel = time_matrix.get(travel_key, 1e6)
            arrival = state['time'] + t_travel
            start_feasible = max(arrival, tw_lower[t_idx])
            
            # Basic time window check
            if start_feasible > tw_upper[t_idx]:
                continue
            
            # Planning horizon check (service + return)
            finish_time = start_feasible + service_times[t_idx]
            return_key = f"{target_task}_{state['dest_node']}"
            t_return = time_matrix.get(return_key, 1e6)
            if finish_time + t_return > planning_horizon:
                continue
                
            # Fuel check (Total = spent + travel + service + return)
            f_travel = t_travel * beta[k] * tug_hp[k]
            f_service = service_times[t_idx] * alpha[k] * tug_hp[k]
            f_return = t_return * beta[k] * tug_hp[k]
            
            if state['fuel_spent'] + f_travel + f_service + f_return <= fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'start': start_feasible,
                    'hp': tug_hp[k]
                })
        
        # Sort by earliest start time to minimize delays
        candidates.sort(key=lambda x: x['start'])
        
        selected_tugs = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            final_start_time = max(final_start_time, cand['start'])
            
            if current_hp >= req_hp:
                # Check if we exceeded max_tugs while meeting HP
                if len(selected_tugs) <= max_tugs:
                    # Final synchronization check: can all selected tugboats start at final_start_time?
                    # Since final_start_time >= any cand['start'], and cand['start'] <= tw_upper,
                    # we only need to check if final_start_time <= tw_upper.
                    if final_start_time <= tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=final_start_time
                        ), algorithm_data
                break
            if len(selected_tugs) >= max_tugs:
                break

    return None, algorithm_data
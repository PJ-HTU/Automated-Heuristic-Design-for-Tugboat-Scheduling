import random
from typing import List, Dict, Union

def collaborative_regret_safe_v7n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Regret-based Collaborative heuristic with strict feasibility guarding.
    Fixes: Fuel capacity checks, Base capacity limits, and Return-to-base timing.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Pre-calculate current base usage to respect C7/C8
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            base_usage[tug_base_map[k]] += 1

    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    task_candidates = []

    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id - 1]
        max_vessels = task_max_tugs[task_id - 1]
        
        valid_tugs_for_task = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            dest_node = num_tasks + abs(base_id)
            
            # Check Base Capacity if this is a new dispatch
            if not route and base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                continue
                
            # Current state of tugboat
            current_fuel_used = 0.0
            if not route:
                last_node = base_id
                ready_time = 0.0
            else:
                # Calculate cumulative fuel and time for existing route
                curr_node = base_id
                curr_time = 0.0
                for node in route:
                    # Transit to task
                    t_move = time_matrix.get(f"{curr_node}_{node}", 999.0)
                    current_fuel_used += t_move * tug_beta[k] * tug_hp[k]
                    # Service
                    st = current_sol.task_start_times[node]
                    current_fuel_used += task_service_time[node-1] * tug_alpha[k] * tug_hp[k]
                    curr_node = node
                    curr_time = st + task_service_time[node-1]
                last_node = curr_node
                ready_time = curr_time

            # 3. FEASIBILITY CHECK: Addition of new task
            # A. Time Window & Reachability
            t_to_task = time_matrix.get(f"{last_node}_{task_id}", 999.0)
            arrival_at_task = ready_time + t_to_task
            start_time = max(arrival_at_task, task_tw_lower[task_id - 1])
            
            if start_time > task_tw_upper[task_id - 1]:
                continue
                
            # B. Fuel & Return-to-Base
            service_fuel = task_service_time[task_id-1] * tug_alpha[k] * tug_hp[k]
            t_to_base = time_matrix.get(f"{task_id}_{dest_node}", 999.0)
            return_fuel = t_to_base * tug_beta[k] * tug_hp[k]
            transit_fuel = t_to_task * tug_beta[k] * tug_hp[k]
            
            total_fuel_if_added = current_fuel_used + transit_fuel + service_fuel + return_fuel
            finish_time = start_time + task_service_time[task_id-1] + t_to_base
            
            if total_fuel_if_added <= tug_fuel_cap[k] and finish_time <= planning_horizon:
                valid_tugs_for_task.append({
                    'id': k,
                    'start_time': start_time,
                    'cost': transit_fuel + service_fuel,
                    'hp': tug_hp[k]
                })

        # 4. Collaborative Selection
        if not valid_tugs_for_task:
            continue
            
        # Sort by earliest start time, then fuel efficiency
        valid_tugs_for_task.sort(key=lambda x: (x['start_time'], x['cost']))
        
        selected_tugs = []
        total_hp = 0.0
        max_start = 0.0
        for tug in valid_tugs_for_task:
            selected_tugs.append(tug['id'])
            total_hp += tug['hp']
            max_start = max(max_start, tug['start_time'])
            if total_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        if total_hp >= req_hp:
            # Calculate Regret-like priority: Tightness + HP Importance
            tw_width = task_tw_upper[task_id-1] - task_tw_lower[task_id-1]
            priority = (req_hp / 100.0) - (tw_width * 2.0) - (max_start * 0.5)
            task_candidates.append((priority, selected_tugs, task_id, max_start))

    if not task_candidates:
        return None, algorithm_data

    # 5. Execute best candidate
    task_candidates.sort(key=lambda x: x[0], reverse=True)
    _, best_tugs, best_task, best_start = task_candidates[0]
    
    return AppendTaskOperator(tugboat_ids=best_tugs, task_id=best_task, start_time=best_start), algorithm_data
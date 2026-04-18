import numpy as np
import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_collaborative_v4m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A feasibility-guaranteed heuristic that prioritizes bottleneck tasks.
    
    Fixes:
    - Accurate fuel tracking (transit + service + return-to-base).
    - Base capacity constraint (delta_b) tracking.
    - Synchronized start times for collaborative tasks.
    - Removal of unsafe random fallbacks.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    durations = problem_state['task_service_time']
    hp_tug = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_assignments = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Track current state (Feasibility Foundation)
    tugboat_times = [0.0] * num_tugboats
    tugboat_fuels = [0.0] * num_tugboats
    tugboat_nodes = [0] * num_tugboats # 0 is placeholder, will use base_id
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
    completed_tasks = set()

    for k in range(num_tugboats):
        base_id = base_assignments[k]
        route = current_sol.routes[k]
        if not route:
            tugboat_nodes[k] = base_id
            tugboat_times[k] = 0.0
            tugboat_fuels[k] = 0.0
        else:
            base_usage[base_id] += 1
            # Calculate cumulative time and fuel for existing route
            curr_node = base_id
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task_id in route:
                completed_tasks.add(task_id)
                t_idx = task_id - 1
                
                # Transit to task
                move_key = f"{curr_node}_{task_id}"
                transit_time = time_matrix.get(move_key, 0.0)
                arrival_time = curr_time + transit_time
                start_time = max(arrival_time, tw_lower[t_idx])
                
                curr_fuel += transit_time * beta[k] * hp_tug[k] # Transit fuel
                curr_fuel += durations[t_idx] * alpha[k] * hp_tug[k] # Service fuel
                
                curr_time = start_time + durations[t_idx]
                curr_node = task_id
            
            tugboat_nodes[k] = curr_node
            tugboat_times[k] = curr_time
            tugboat_fuels[k] = curr_fuel

    # 3. Identify and score candidates
    uncompleted_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        # Priority: Tight window, high HP requirement
        tw_width = max(0.1, tw_upper[idx] - tw_lower[idx])
        hp_demand = task_min_hp[idx]
        score = (hp_demand / 1000.0) + (1.0 / tw_width)
        task_scores.append((t_id, score))
    
    task_scores.sort(key=lambda x: x[1], reverse=True)

    # 4. Try assignments with strict feasibility checks
    for task_id, _ in task_scores:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            base_id = base_assignments[k]
            
            # Check Base Capacity (C7) if this is the first task for the tugboat
            if not current_sol.routes[k]:
                if base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                    continue

            # Time Propagation (C12, C13)
            move_key = f"{tugboat_nodes[k]}_{task_id}"
            if move_key not in time_matrix: continue
            
            transit_time = time_matrix[move_key]
            earliest_arrival = tugboat_times[k] + transit_time
            ready_time = max(earliest_arrival, tw_lower[t_idx])
            
            if ready_time > tw_upper[t_idx]: continue
            
            # Fuel and Return-to-Base Check (C14, C4)
            # Must be able to complete task AND return to home base
            return_node = num_tasks + abs(base_id)
            return_key = f"{task_id}_{return_node}"
            if return_key not in time_matrix: continue
            
            return_transit = time_matrix[return_key]
            
            transit_fuel = transit_time * beta[k] * hp_tug[k]
            service_fuel = durations[t_idx] * alpha[k] * hp_tug[k]
            return_fuel = return_transit * beta[k] * hp_tug[k]
            
            total_projected_fuel = tugboat_fuels[k] + transit_fuel + service_fuel + return_fuel
            total_projected_time = ready_time + durations[t_idx] + return_transit
            
            if total_projected_fuel <= fuel_cap[k] and total_projected_time <= planning_horizon:
                candidates.append({
                    'id': k,
                    'ready_time': ready_time,
                    'hp': hp_tug[k]
                })
        
        if not candidates:
            continue
            
        # Sort by earliest ready time to minimize waiting
        candidates.sort(key=lambda x: x['ready_time'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_ready = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_ready = max(latest_ready, cand['ready_time'])
            
            # If we met HP requirements, verify all selected tugs can still start at latest_ready
            if current_hp >= req_hp:
                # Re-verify latest_ready against all selected tugs' tw_upper
                if latest_ready <= tw_upper[t_idx]:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_ready
                    ), algorithm_data
                else:
                    # If synchronized start fails, backtrack and keep searching
                    selected_tugs.pop()
                    current_hp -= cand['hp']
            
            if len(selected_tugs) >= max_tugs:
                break

    return None, algorithm_data
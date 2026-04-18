import numpy as np
from typing import List, Dict, Union, Tuple

def robust_bottleneck_greedy_v4m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic for MTRSP-MB with strict feasibility enforcement.
    Fixes base capacity, fuel limits, and return-to-base constraints.
    """
    
    # 1. Extract Problem Data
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
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Task Prioritization: Tightest Windows First
    def task_priority_score(t_idx):
        idx = t_idx - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        return tw_width

    uncompleted_tasks.sort(key=task_priority_score)

    # 4. Resource Tracking (State Reconstruction)
    tug_available_at = [0.0] * num_tugboats
    tug_current_node = [0] * num_tugboats
    tug_fuel_consumed = [0.0] * num_tugboats
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}

    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        route = current_sol.routes[k]
        base_usage[base_id] += 1 if len(route) > 0 else 0
        
        # Calculate existing fuel and time
        curr_node = base_id
        curr_time = 0.0
        fuel = 0.0
        
        for task_id in route:
            # Transit to task
            travel_key = f"{curr_node}_{task_id}"
            t_travel = time_matrix.get(travel_key, 0.0)
            fuel += t_travel * tug_beta[k] * tug_hp[k]
            
            # Start task
            start_t = max(curr_time + t_travel, task_tw_lower[task_id-1])
            # Service
            fuel += task_duration[task_id-1] * tug_alpha[k] * tug_hp[k]
            
            curr_node = task_id
            curr_time = start_t + task_duration[task_id-1]
            
        tug_current_node[k] = curr_node
        tug_available_at[k] = curr_time
        tug_fuel_consumed[k] = fuel

    # 5. Greedy Search for Feasible Insertion
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            
            # Check Base Capacity (C7): If tugboat not yet used, check if base has room
            if not current_sol.routes[k] and base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                continue
            
            curr_node = tug_current_node[k]
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            earliest_reach = tug_available_at[k] + t_travel
            
            # Time Window (C10) & Planning Horizon (C11)
            if earliest_reach <= task_tw_upper[idx] and (max(earliest_reach, task_tw_lower[idx]) + task_duration[idx] <= planning_horizon):
                arrival_time = max(earliest_reach, task_tw_lower[idx])
                
                # Preliminary Fuel Check (C14): Transit + Service + Return to Base
                fuel_transit = t_travel * tug_beta[k] * tug_hp[k]
                fuel_service = task_duration[idx] * tug_alpha[k] * tug_hp[k]
                
                # Return node mapping: n - b
                return_node = num_tasks + abs(base_id)
                return_key = f"{task_id}_{return_node}"
                t_return = time_matrix.get(return_key, 0.0)
                fuel_return = t_return * tug_beta[k] * tug_hp[k]
                
                total_est_fuel = tug_fuel_consumed[k] + fuel_transit + fuel_service + fuel_return
                
                # Check fuel capacity and return time feasibility
                if total_est_fuel <= tug_fuel_cap[k] and (arrival_time + task_duration[idx] + t_return <= planning_horizon):
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k],
                        'fuel_inc': fuel_transit + fuel_service
                    })
        
        if not candidates: continue
            
        # Select tugboats: Sort by earliest arrival, then highest HP
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        earliest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_start = max(earliest_start, cand['arrival'])
            if current_hp >= min_hp_req or len(selected_tugs) >= max_vessels:
                break
        
        # Final validation of the group
        if current_hp >= min_hp_req and len(selected_tugs) <= max_vessels:
            # Re-check feasibility for all selected tugboats at the unified start time
            group_feasible = True
            for k_id in selected_tugs:
                base_id = tug_base_map[k_id]
                return_node = num_tasks + abs(base_id)
                t_return = time_matrix.get(f"{task_id}_{return_node}", 0.0)
                if earliest_start + task_duration[idx] + t_return > planning_horizon:
                    group_feasible = False
                    break
            
            if group_feasible:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=earliest_start
                ), algorithm_data

    return None, algorithm_data
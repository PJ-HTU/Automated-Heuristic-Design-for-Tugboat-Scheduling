import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_v8s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Collaborative Greedy Heuristic with strict feasibility checks.
    Fixes: Base Capacity, Fuel Capacity, and Return-to-Base constraints.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # Calculate current base usage (number of tugboats already dispatched)
    # Bases are indexed -1, -2, ... in problem, but base_capacity is 0-indexed
    base_usage = {} 
    for k, route in enumerate(solution.routes):
        if route:
            b_idx = abs(tugboat_base_map[k]) - 1
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1

    # Sort tasks by tightness and power requirements
    def get_priority(task_idx):
        t_idx = task_idx - 1
        window_size = max(0.1, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        return task_tw_lower[t_idx] + 0.5 * window_size - (task_min_hp[t_idx] / 1000.0)

    uncompleted.sort(key=get_priority)

    for task_id in uncompleted:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_v = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            route = solution.routes[k]
            base_id = tugboat_base_map[k]
            b_idx = abs(base_id) - 1
            
            # Constraint: Base Capacity (only if tugboat is starting its first task)
            if not route and base_usage.get(b_idx, 0) >= base_capacity[b_idx]:
                continue
                
            # Determine current state of tugboat
            current_fuel = 0.0
            if not route:
                last_node = base_id
                available_time = 0.0
            else:
                last_node = route[0] # Start from base
                # Re-calculate fuel and time for existing route
                available_time = 0.0
                # Transit from base to first task
                key = f"{base_id}_{route[0]}"
                t_travel = time_matrix.get(key, 0)
                current_fuel += t_travel * beta[k] * tugboat_hp[k]
                available_time = max(t_travel, task_tw_lower[route[0]-1])
                
                # Intermediate tasks
                for i in range(len(route)):
                    curr_t = route[i]
                    # Service
                    current_fuel += task_service_time[curr_t-1] * alpha[k] * tugboat_hp[k]
                    available_time += task_service_time[curr_t-1]
                    if i < len(route) - 1:
                        next_t = route[i+1]
                        key = f"{curr_t}_{next_t}"
                        t_travel = time_matrix.get(key, 0)
                        current_fuel += t_travel * beta[k] * tugboat_hp[k]
                        available_time = max(available_time + t_travel, task_tw_lower[next_t-1])
                last_node = route[-1]

            # Feasibility Check: Travel to new task
            travel_key = f"{last_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = available_time + travel_time
            if arrival_time > task_tw_upper[t_idx]: continue
            
            start_time = max(arrival_time, task_tw_lower[t_idx])
            service_fuel = task_service_time[t_idx] * alpha[k] * tugboat_hp[k]
            transit_fuel = travel_time * beta[k] * tugboat_hp[k]
            
            # Feasibility Check: Return to base after this task
            return_node = num_tasks + abs(base_id)
            return_key = f"{task_id}_{return_node}"
            if return_key not in time_matrix: continue
            
            return_travel = time_matrix[return_key]
            return_time = start_time + task_service_time[t_idx] + return_travel
            if return_time > planning_horizon: continue
            
            return_fuel = return_travel * beta[k] * tugboat_hp[k]
            
            # Feasibility Check: Total Fuel
            if current_fuel + transit_fuel + service_fuel + return_fuel > fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'earliest_start': start_time,
                'hp': tugboat_hp[k],
                'cost': transit_fuel + service_fuel
            })

        if not candidates: continue
        
        # Collaborative logic: Find a group that can start at the same time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        for cand in candidates:
            sync_start = cand['earliest_start']
            coalition = []
            total_hp = 0.0
            
            for c in candidates:
                if c['earliest_start'] <= sync_start:
                    coalition.append(c['id'])
                    total_hp += c['hp']
                if total_hp >= req_hp and len(coalition) <= max_v:
                    from AppendTaskOperator import AppendTaskOperator
                    return AppendTaskOperator(coalition, task_id, sync_start), algorithm_data
                    
    return None, algorithm_data
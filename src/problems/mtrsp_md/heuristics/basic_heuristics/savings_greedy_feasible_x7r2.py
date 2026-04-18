import math
from typing import List, Dict, Union, Tuple

def savings_greedy_feasible_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust savings-inspired greedy heuristic that prioritizes feasibility.
    It checks Horsepower, Time Windows, Fuel Capacity, and Base Capacity 
    before suggesting an AppendTaskOperator.
    """
    # 1. Extract Problem Data
    n = problem_state['num_tasks']
    m = problem_state['num_tugboats']
    p = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks and current state
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, n + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Calculate current base usage
    base_usage = {} # base_index: count
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_idx = abs(tug_base[k]) - 1
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1

    def get_fuel_consumption(k, route, new_task_id, start_time):
        """Calculates total fuel if new_task_id is added to tugboat k's route."""
        total_fuel = 0
        curr_time = 0
        b_id = tug_base[k]
        dest_node = n - b_id
        
        # Current route fuel
        prev_node = b_id
        temp_time = 0
        for tid in route:
            # Travel to task
            travel_key = f"{prev_node}_{tid}"
            travel_t = time_matrix.get(travel_key, 0)
            total_fuel += travel_t * tug_beta[k] * tug_hp[k]
            # Service
            total_fuel += problem_state['task_service_time'][tid-1] * tug_alpha[k] * tug_hp[k]
            prev_node = tid
            
        # Add the proposed task
        travel_key = f"{prev_node}_{new_task_id}"
        travel_t = time_matrix.get(travel_key, 0)
        total_fuel += travel_t * tug_beta[k] * tug_hp[k]
        total_fuel += problem_state['task_service_time'][new_task_id-1] * tug_alpha[k] * tug_hp[k]
        
        # Return to base
        return_key = f"{new_task_id}_{dest_node}"
        return_t = time_matrix.get(return_key, 0)
        total_fuel += return_t * tug_beta[k] * tug_hp[k]
        
        return total_fuel

    # 3. Greedy Selection with Feasibility Checks
    # Sort unserved tasks by urgency (earliest deadline)
    unserved_tasks.sort(key=lambda x: problem_state['task_time_window_lower'][x-1])

    for task_id in unserved_tasks:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Find available tugboats for this task
        candidate_tugs = []
        for k in range(m):
            b_id = tug_base[k]
            b_idx = abs(b_id) - 1
            
            # Check Base Capacity (if starting a new route)
            if len(current_sol.routes[k]) == 0:
                if base_usage.get(b_idx, 0) >= base_caps[b_idx]:
                    continue
            
            # Determine Arrival Time
            if len(current_sol.routes[k]) == 0:
                arrival_time = time_matrix.get(f"{b_id}_{task_id}", 0)
            else:
                last_task = current_sol.routes[k][-1]
                finish_prev = current_sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
                arrival_time = finish_prev + time_matrix.get(f"{last_task}_{task_id}", 0)
            
            # Time Window Feasibility
            start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
            if start_time > problem_state['task_time_window_upper'][task_id-1]:
                continue
            
            # Planning Horizon (including return trip)
            duration = problem_state['task_service_time'][task_id-1]
            return_t = time_matrix.get(f"{task_id}_{n-b_id}", 0)
            if start_time + duration + return_t > planning_horizon:
                continue
                
            # Fuel Feasibility
            if get_fuel_consumption(k, current_sol.routes[k], task_id, start_time) > tug_fuel_cap[k]:
                continue
                
            candidate_tugs.append((k, start_time, tug_hp[k]))

        # Check if we can satisfy HP requirement with available tugs
        if not candidate_tugs:
            continue
            
        # Sort candidates: prioritize those already on a route to save base capacity, then by HP
        candidate_tugs.sort(key=lambda x: (len(current_sol.routes[x[0]]) == 0, -x[2]))
        
        selected_tugs = []
        current_hp = 0
        latest_start = 0
        
        for k_id, s_t, hp in candidate_tugs:
            selected_tugs.append(k_id)
            current_hp += hp
            latest_start = max(latest_start, s_t)
            if current_hp >= required_hp or len(selected_tugs) >= max_vessels:
                break
        
        if current_hp >= required_hp:
            # Final check: can all selected tugboats actually start at 'latest_start'?
            # (In some cases, the latest_start might push a tugboat past its window)
            feasible_group = True
            for k_id in selected_tugs:
                if latest_start > problem_state['task_time_window_upper'][task_id-1]:
                    feasible_group = False
                    break
            
            if feasible_group:
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_start), algorithm_data

    return None, algorithm_data
import math
from typing import List, Dict, Union, Tuple

def robust_savings_merger_f7x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a robust Savings-based constructive heuristic for MTRSP-MB.
    Fixed to ensure feasibility regarding base capacity, fuel limits, and return-to-base timing.
    """
    # 1. Extract problem constraints and data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Base Usage (C7/C8 Constraint)
    # base_id is negative (-1, -2...). Map to index 0, 1...
    base_usage = [0] * num_bases
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            base_idx = abs(tug_base_map[k]) - 1
            base_usage[base_idx] += 1

    # 4. Savings Matrix (S_ij = d_0i + d_j0 - d_ij)
    # We use the first base as a reference for the global savings logic
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            d_base_i = time_matrix.get(f"-1_{i}", 10.0)
            d_j_base = time_matrix.get(f"{j}_{num_tasks + 1}", 10.0)
            d_i_j = time_matrix.get(f"{i}_{j}", 100.0)
            val = d_base_i + d_j_base - d_i_j
            if val > 0:
                savings.append((val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)
    potential_tasks = [s[1] for s in savings] + unserved_tasks
    
    # Track tried tasks to avoid redundant heavy checks
    tried_tasks = set()

    for task_id in potential_tasks:
        if task_id in tried_tasks: continue
        tried_tasks.add(task_id)
        
        req_hp = task_min_hp[task_id - 1]
        max_tugs = task_max_tugs[task_id - 1]
        
        eligible_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            base_idx = abs(base_id) - 1
            
            # Constraint C7: Base Capacity Check
            # If tugboat is starting a new route, check if base has capacity
            if not route and base_usage[base_idx] >= base_capacity[base_idx]:
                continue
            
            # Calculate current state of tugboat (Time and Fuel)
            curr_time = 0.0
            curr_fuel_spent = 0.0
            curr_loc = base_id
            
            # Reconstruct current fuel consumption for tugboat k
            for idx, tid in enumerate(route):
                prev_loc = base_id if idx == 0 else route[idx-1]
                t_travel = time_matrix.get(f"{prev_loc}_{tid}", 0.0)
                # Travel fuel
                curr_fuel_spent += t_travel * tug_beta[k] * tug_hp[k]
                # Service fuel
                curr_fuel_spent += duration[tid-1] * tug_alpha[k] * tug_hp[k]
                # Time propagation
                curr_time = max(curr_time + t_travel, tw_lower[tid-1]) + duration[tid-1]
                curr_loc = tid

            # Evaluate adding task_id
            t_to_task = time_matrix.get(f"{curr_loc}_{task_id}", 1e6)
            arrival_at_task = curr_time + t_to_task
            
            # Constraint C10: Time Window
            if arrival_at_task > tw_upper[task_id-1]:
                continue
                
            start_time_est = max(arrival_at_task, tw_lower[task_id-1])
            
            # Constraint C11 & C14: Planning Horizon and Fuel (including return)
            t_return = time_matrix.get(f"{task_id}_{num_tasks + abs(base_id)}", 0.0)
            finish_time = start_time_est + duration[task_id-1]
            
            if finish_time + t_return > planning_horizon:
                continue
                
            fuel_to_add = (t_to_task * tug_beta[k] * tug_hp[k]) + \
                          (duration[task_id-1] * tug_alpha[k] * tug_hp[k]) + \
                          (t_return * tug_beta[k] * tug_hp[k])
            
            if curr_fuel_spent + fuel_to_add <= tug_fuel_cap[k]:
                eligible_tugs.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'arrival': arrival_at_task,
                    'start_time': start_time_est
                })
        
        # 5. Form coalition (Heuristic: Smallest HP tugs first to save big ones, or vice versa)
        # Here we use highest HP first to minimize the number of tugs used (easier for C1)
        eligible_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        for tug in eligible_tugs:
            selected_tugs.append(tug['id'])
            accumulated_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['start_time'])
            
            if accumulated_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final start time for all tugs must be synchronized
                    # Ensure synchronized start time doesn't violate TW upper
                    if latest_arrival <= tw_upper[task_id-1]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_arrival
                        ), algorithm_data
                break
            
            if len(selected_tugs) >= max_tugs:
                break

    return None, algorithm_data
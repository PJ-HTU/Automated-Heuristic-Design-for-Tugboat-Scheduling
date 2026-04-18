import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_greedy_v8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic for MTRSP-MB that prioritizes feasibility.
    Checks fuel, timing, base capacity, and collaborative synchronization.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']

    current_sol = problem_state['current_solution']
    
    # Identify completed tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Sort uncompleted tasks by Bottleneck Score (Urgency and Difficulty)
    def get_bottleneck_score(t_idx):
        # Priority: Earlier deadline, then higher horsepower requirement
        return task_tw_upper[t_idx] - (task_min_hp[t_idx] / 5000.0)

    uncompleted_tasks.sort(key=get_bottleneck_score)

    # 3. Track current state of tugboats from current_solution
    tug_node = {}        # Last node occupied by tugboat
    tug_time = {}        # Time when tugboat is free
    tug_fuel_spent = {}  # Cumulative fuel spent
    base_usage = {b: 0 for b in range(-num_bases, 0)}

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base[k]
        
        # Calculate existing consumption and state
        curr_node = home_base
        curr_time = 0.0
        fuel = 0.0
        
        if route:
            base_usage[home_base] += 1
            for task_id in route:
                # Travel to task
                t_key = f"{curr_node}_{task_id + 1}"
                travel_t = time_matrix.get(t_key, 0.0)
                # Service
                start_t = current_sol.task_start_times[task_id]
                fuel += travel_t * beta[k] * tugboat_hp[k]
                fuel += task_service_time[task_id] * alpha[k] * tugboat_hp[k]
                
                curr_node = task_id + 1
                curr_time = start_t + task_service_time[task_id]
        
        tug_node[k] = curr_node
        tug_time[k] = curr_time
        tug_fuel_spent[k] = fuel

    # 4. Greedy search for the first feasible task-tugboat assignment
    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id]
        max_tugs = task_max_tugs[task_id]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tugboat_base[k]
            
            # C7: Base capacity check (only if tugboat hasn't started yet)
            if tug_node[k] == home_base and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
            
            # C12/C13: Travel time and arrival
            travel_key = f"{tug_node[k]}_{task_id + 1}"
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = tug_time[k] + travel_time
            
            # C10: Early feasibility check (can reach before TW ends)
            if arrival_time > task_tw_upper[task_id]:
                continue
                
            # C14: Fuel and Return Trip Check (Pre-calculation)
            # Must be able to: 1. Travel to task, 2. Serve, 3. Return to home base
            return_node = num_tasks + abs(home_base)
            return_key = f"{task_id + 1}_{return_node}"
            return_time = time_matrix.get(return_key, 1e6)
            
            fuel_to_task = travel_time * beta[k] * tugboat_hp[k]
            fuel_service = task_service_time[task_id] * alpha[k] * tugboat_hp[k]
            fuel_return = return_time * beta[k] * tugboat_hp[k]
            
            total_projected_fuel = tug_fuel_spent[k] + fuel_to_task + fuel_service + fuel_return
            
            if total_projected_fuel > fuel_cap[k]:
                continue
                
            # C11: Planning horizon check (must return to base in time)
            # Service start must be >= arrival_time and >= task_tw_lower
            est_start = max(arrival_time, task_tw_lower[task_id])
            if est_start + task_service_time[task_id] + return_time > planning_horizon:
                continue

            candidates.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tugboat_hp[k],
                'projected_start': est_start
            })
        
        if not candidates:
            continue
            
        # Sort candidates by arrival time to minimize delay
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        group_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            group_arrival = max(group_arrival, cand['arrival'])
            
            # Check if current group satisfies task requirements
            final_start = max(group_arrival, task_tw_lower[task_id])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final feasibility check for the whole group (synchronization)
                    if final_start <= task_tw_upper[task_id]:
                        # Success: Return operator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start
                        ), algorithm_data
                break # Cannot satisfy with more tugs if this group failed max_tugs

    return None, algorithm_data
import math
from typing import List, Dict, Union, Tuple

def robust_synergy_greedy_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved greedy heuristic with strict feasibility checks for:
    1. Base dispatch capacity (C7).
    2. Fuel capacity including return trip (C14).
    3. Planning horizon including return trip (C11).
    4. Multi-tugboat horsepower requirements (C2).
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Base Usage (C7: Base Capacity)
    # Mapping: base index (e.g., -1) to count of tugboats already dispatched
    base_usage = {}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_idx = tugboat_base[k]
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1

    # 4. Calculate current state of tugboats (Position, Time, Fuel)
    tugboat_info = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base[k]
        
        fuel_used = 0.0
        curr_time = 0.0
        last_node = home_base
        
        # Re-trace route to calculate current fuel and time accurately
        for i, task_id in enumerate(route):
            # Travel to task
            travel_key = f"{last_node}_{task_id}"
            t_travel = time_matrix.get(travel_key, 0.0)
            fuel_used += t_travel * tugboat_beta[k] * tugboat_hp[k]
            
            # Start task
            start_t = current_sol.task_start_times[task_id]
            curr_time = start_t + task_service_time[task_id-1]
            
            # Service fuel
            fuel_used += task_service_time[task_id-1] * tugboat_alpha[k] * tugboat_hp[k]
            last_node = task_id
            
        tugboat_info[k] = {'last_node': last_node, 'time': curr_time, 'fuel': fuel_used}

    # 5. Greedy Search for best task
    best_task = None
    best_tugboats = []
    best_start_time = -1
    max_score = -float('inf')

    # Sort tasks by urgency
    uncompleted_tasks.sort(key=lambda x: tw_lower[x-1])

    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_v = task_max_tugs[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            info = tugboat_info[k]
            home_base = tugboat_base[k]
            dest_node = num_tasks + abs(home_base)
            
            # Check Base Capacity (C7) if tugboat is starting its first task
            if info['last_node'] == home_base:
                if base_usage.get(home_base, 0) >= base_capacity[abs(home_base)-1]:
                    continue
            
            # Travel to task
            travel_to_key = f"{info['last_node']}_{task_id}"
            t_to = time_matrix.get(travel_to_key, 999.0)
            arrival_time = info['time'] + t_to
            ready_time = max(arrival_time, tw_lower[task_id-1])
            
            # Feasibility check: Time Window (C10)
            if ready_time > tw_upper[task_id-1]:
                continue
            
            # Feasibility check: Return to base (C11 & C14)
            # Must be able to finish service AND return to base within horizon and fuel
            finish_time = ready_time + task_service_time[task_id-1]
            travel_back_key = f"{task_id}_{dest_node}"
            t_back = time_matrix.get(travel_back_key, 999.0)
            
            if finish_time + t_back > planning_horizon:
                continue
                
            fuel_to = t_to * tugboat_beta[k] * tugboat_hp[k]
            fuel_service = task_service_time[task_id-1] * tugboat_alpha[k] * tugboat_hp[k]
            fuel_back = t_back * tugboat_beta[k] * tugboat_hp[k]
            
            if info['fuel'] + fuel_to + fuel_service + fuel_back > tugboat_fuel_cap[k]:
                continue
                
            # If all checks pass, tugboat is a candidate
            efficiency = - (t_to * 1.2 + (ready_time - info['time']) * 0.8)
            candidates.append({'id': k, 'ready': ready_time, 'score': efficiency})
        
        if not candidates:
            continue
            
        # Try to satisfy HP requirement
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        selected_k = []
        current_hp = 0.0
        latest_ready = 0.0
        
        for cand in candidates:
            selected_k.append(cand['id'])
            current_hp += tugboat_hp[cand['id']]
            latest_ready = max(latest_ready, cand['ready'])
            
            if current_hp >= req_hp:
                break
            if len(selected_k) >= max_v:
                break
        
        if current_hp >= req_hp:
            # Task-level scoring
            urgency = 100.0 / (tw_lower[task_id-1] + 1.0)
            resource_efficiency = 1.0 / (len(selected_k) + 0.1)
            score = urgency * resource_efficiency
            
            if score > max_score:
                max_score = score
                best_task = task_id
                best_tugboats = selected_k
                best_start_time = latest_ready

    # 6. Return Operator
    if best_task and best_tugboats:
        return AppendTaskOperator(
            tugboat_ids=best_tugboats,
            task_id=best_task,
            start_time=best_start_time
        ), algorithm_data

    return None, algorithm_data
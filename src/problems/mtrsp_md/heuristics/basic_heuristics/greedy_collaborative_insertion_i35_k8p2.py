import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_insertion_i35_k8p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance Analysis:
    - High penalty for uncompleted tasks (W=10000).
    - Multi-base structure requires careful balancing of tugboat home-base returns.
    - Collaborative tasks (high horsepower) are the primary bottleneck.
    
    Strategy:
    1. Identify all uncompleted tasks and sort them by a 'Tightness-Power' index.
    2. For the most critical uncompleted task, attempt to find a set of tugboats 
       that can collectively satisfy the horsepower requirement.
    3. Use a 'Virtual Arrival Time' look-ahead: calculate the earliest possible 
       time tugboats from different bases can arrive at the task location.
    4. Prioritize tugboats with lower fuel consumption rates and existing route slack.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify uncompleted tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort uncompleted tasks by time window urgency and horsepower requirement
    # Instance 35 tends to favor tasks that can be "packed" early
    uncompleted_tasks.sort(key=lambda x: (tw_lower[x-1], task_min_hp[x-1]))

    # 3. Helper to get current location and time of a tugboat
    def get_tugboat_status(k: int):
        route = routes[k]
        home_base = tug_base[k]
        if not route:
            return home_base, 0.0, 0.0 # location (node_id), ready_time, fuel_used
        
        last_task = route[-1]
        ready_time = task_start_times[last_task] + service_times[last_task-1]
        
        # Calculate fuel used so far (simplified estimate)
        fuel = 0.0
        curr = home_base
        curr_time = 0.0
        for task in route:
            # Transit to task
            travel_key = f"{curr}_{task}"
            t_travel = time_matrix.get(travel_key, 1000.0)
            fuel += t_travel * beta_k[k] * tug_hp[k]
            # Service
            fuel += service_times[task-1] * alpha_k[k] * tug_hp[k]
            curr = task
        
        return last_task, ready_time, fuel

    # 4. Try to insert the most promising uncompleted task
    for target_task in uncompleted_tasks:
        required_hp = task_min_hp[target_task-1]
        max_vessels = task_max_tugs[target_task-1]
        
        # Find candidate tugboats
        candidates = []
        for k in range(num_tugboats):
            last_node, ready_time, fuel_so_far = get_tugboat_status(k)
            travel_key = f"{last_node}_{target_task}"
            travel_time = time_matrix.get(travel_key, 1000.0)
            arrival_time = ready_time + travel_time
            
            # Check if this tugboat can reach the task within time window
            if arrival_time <= tw_upper[target_task-1]:
                # Check fuel for this leg + service + return to base
                service_fuel = service_times[target_task-1] * alpha_k[k] * tug_hp[k]
                transit_fuel = travel_time * beta_k[k] * tug_hp[k]
                
                # Estimate return fuel (to home base destination node: n + |base_id|)
                home_base_idx = abs(tug_base[k])
                return_node = num_tasks + home_base_idx
                return_key = f"{target_task}_{return_node}"
                return_fuel = time_matrix.get(return_key, 1000.0) * beta_k[k] * tug_hp[k]
                
                if fuel_so_far + transit_fuel + service_fuel + return_fuel <= fuel_cap[k]:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k],
                        'efficiency': alpha_k[k] + beta_k[k]
                    })
        
        # Sort candidates by arrival time and efficiency
        candidates.sort(key=lambda x: (max(x['arrival'], tw_lower[target_task-1]), x['efficiency']))
        
        # Select subset of tugboats to meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid group!
                    start_time = max(latest_arrival, tw_lower[target_task-1])
                    
                    # Create the operator
                    from main import AppendTaskOperator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task,
                        start_time=start_time
                    )
                    return op, algorithm_data
                else:
                    # Too many tugboats, try to find higher HP ones by sorting differently
                    selected_tugs = []
                    current_hp = 0.0
                    latest_arrival = 0.0
                    candidates.sort(key=lambda x: x['hp'], reverse=True)
                    # Re-run selection once with HP priority
                    for cand2 in candidates:
                        selected_tugs.append(cand2['id'])
                        current_hp += cand2['hp']
                        latest_arrival = max(latest_arrival, cand2['arrival'])
                        if current_hp >= required_hp:
                            if len(selected_tugs) <= max_vessels:
                                start_time = max(latest_arrival, tw_lower[target_task-1])
                                op = AppendTaskOperator(
                                    tugboat_ids=selected_tugs,
                                    task_id=target_task,
                                    start_time=start_time
                                )
                                return op, algorithm_data
                            break
                    break # Move to next task if HP priority fails

    # 5. If no insertion found, return None
    return None, algorithm_data
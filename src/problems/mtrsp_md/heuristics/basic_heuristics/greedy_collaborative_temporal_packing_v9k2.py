import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_temporal_packing_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Characteristics addressed:
    - Collaborative task handling: Prioritizes tasks requiring multiple tugboats or high horsepower.
    - Temporal Packing: Uses a greedy approach with a 'look-ahead' for time window tightness.
    - Base-Awareness: Selects tugboats based on proximity and available fuel to minimize transit.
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
    
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Custom Scoring: Prioritize tasks with tight windows and high coordination needs
    def get_task_score(t_idx):
        # Indexing for lists is 0-based (t_idx-1)
        idx = t_idx - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Smaller window and higher HP requirement = higher priority
        return (1.0 / (window_width + 0.1)) * (task_min_hp[idx] ** 0.5)

    uncompleted_tasks.sort(key=get_task_score, reverse=True)

    # 4. Find the best task and tugboat combination
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Evaluate each tugboat's ability to reach this task
        candidate_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            # Determine current location and time
            if not route:
                curr_node = str(base_id)
                curr_time = 0.0
                curr_fuel = 0.0
            else:
                curr_node = str(route[-1])
                curr_time = current_sol.task_start_times[route[-1]] + task_service_time[route[-1] - 1]
                # Approximation of fuel used (not perfect, but used for ranking)
                curr_fuel = 0.0 

            # Travel time to task
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix:
                continue
                
            arrival_time = curr_time + time_matrix[travel_key]
            earliest_start = max(arrival_time, task_tw_lower[idx])
            
            # Check feasibility (Time)
            if earliest_start > task_tw_upper[idx]:
                continue
            
            # Distance to home base after task (for fuel check)
            dest_node = num_tasks + abs(base_id)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix:
                continue
                
            # Basic fuel estimation
            service_fuel = tug_alpha[k] * tug_hp[k] * task_service_time[idx]
            transit_fuel = tug_beta[k] * tug_hp[k] * (time_matrix[travel_key] + time_matrix[return_key])
            
            if service_fuel + transit_fuel > tug_fuel_cap[k]:
                continue
                
            candidate_tugs.append({
                'id': k,
                'start_time': earliest_start,
                'hp': tug_hp[k],
                'cost': transit_fuel + service_fuel
            })
            
        # 5. Try to satisfy horsepower requirement with available tugs
        if not candidate_tugs:
            continue
            
        # Sort candidates by arrival time and fuel efficiency
        candidate_tugs.sort(key=lambda x: (x['start_time'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['start_time'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Check if requirements met
        if current_hp >= required_hp and latest_arrival <= task_tw_upper[idx]:
            # Found a valid assignment!
            # Use AppendTaskOperator for the selected tugboats
            from copy import deepcopy
            
            # In our framework, we use the AppendTaskOperator
            # Note: We return the operator directly.
            # We need to ensure we provide the actual class name as per the environment.
            try:
                # This is a placeholder for the logic; the caller expects the operator instance
                operator = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                )
                return operator, algorithm_data
            except NameError:
                # Fallback if the environment requires specific import or reference
                return None, algorithm_data

    # If no task can be appended
    return None, algorithm_data
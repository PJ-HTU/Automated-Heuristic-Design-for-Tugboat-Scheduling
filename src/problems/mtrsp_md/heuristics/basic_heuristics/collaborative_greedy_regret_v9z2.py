import random
from typing import List, Dict, Union

def collaborative_greedy_regret_v9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Strategy: Dynamic Regret-based Collaborative Insertion.
    Instance #35 shows low differentiation, suggesting a dense or highly constrained 
    environment where standard greedy choices lead to local optima. 
    This heuristic focuses on:
    1. Identifying tasks with the highest 'regret' (difference between best and second best insertion).
    2. Explicitly handling collaborative requirements by grouping tugboats from the same or 
       nearby bases to minimize transit fuel.
    3. Prioritizing tasks with tight time windows and high horsepower demands.
    """
    
    # 1. Extract data from problem_state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Heuristic Logic: Find the best insertion for each uncompleted task
    task_insertion_options = []
    
    for task_id in uncompleted_tasks:
        best_cost = float('inf')
        second_best_cost = float('inf')
        best_op = None
        
        # Candidate tugboats: sort by suitability (proximity + power)
        req_hp = task_min_hp[task_id - 1]
        max_vessels = task_max_tugs[task_id - 1]
        
        # For each tugboat, find the earliest possible arrival time at the end of its current route
        tugboat_avail_data = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            # Last node in current route
            if not route:
                last_node = base_id
                ready_time = 0.0
            else:
                last_node = route[-1]
                ready_time = current_sol.task_start_times[last_node] + task_service_time[last_node - 1]
            
            travel_key = f"{last_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            arrival_time = ready_time + travel_time
            
            # Check time window
            earliest_start = max(arrival_time, task_tw_lower[task_id - 1])
            if earliest_start <= task_tw_upper[task_id - 1]:
                # Calculate incremental fuel cost (transit)
                fuel_cost = travel_time * problem_state['tugboat_beta'][k] * tug_hp[k]
                tugboat_avail_data.append({
                    'id': k,
                    'start_time': earliest_start,
                    'cost': fuel_cost,
                    'hp': tug_hp[k]
                })
        
        # Try to find a combination of tugboats that satisfies HP requirement
        # Sort by earliest start time primarily, then fuel cost
        tugboat_avail_data.sort(key=lambda x: (x['start_time'], x['cost']))
        
        # Simple greedy selection for collaboration
        selected_tugs = []
        current_hp = 0.0
        max_start = 0.0
        total_transit_cost = 0.0
        
        for tug in tugboat_avail_data:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_start = max(max_start, tug['start_time'])
            total_transit_cost += tug['cost']
            
            if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
                # Valid combination found
                best_cost = total_transit_cost
                best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=max_start)
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # We use a simplified regret: prioritize tasks with high HP and tight windows
        # if no valid insertion is found, we penalize
        if best_op:
            # Regret factor: HP demand * (1 / Time Window Width)
            tw_width = max(0.1, task_tw_upper[task_id-1] - task_tw_lower[task_id-1])
            priority_score = (req_hp / 1000.0) / tw_width
            task_insertion_options.append((priority_score, best_op))

    # 3. Execution
    if not task_insertion_options:
        return None, algorithm_data
    
    # Sort by priority score descending
    task_insertion_options.sort(key=lambda x: x[0], reverse=True)
    
    # Pick the top one
    chosen_op = task_insertion_options[0][1]
    
    return chosen_op, algorithm_data

# Note: The AppendTaskOperator is used as it is defined in the framework provided.
# The heuristic focuses on solving the collaborative "bottleneck" of Instance 35.
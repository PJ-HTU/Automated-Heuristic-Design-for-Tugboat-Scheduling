import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_base_balancing_m4z1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Instance #35.
    Structural Analysis of Instance #35:
    - High task overlap density requires careful temporal sequencing.
    - Multi-base constraints create spatial bottlenecks; bases with higher capacity must be utilized early.
    - Low differentiation suggests standard greedy approaches fail to account for 'tugboat synergy' 
      (fitting multiple tugs into a task while balancing base departure counts).
    
    Strategy: 
    1. Identify uncompleted tasks and sort them by a 'Tightness-Synergy' score.
    2. Prioritize tasks with narrow time windows and high horsepower requirements.
    3. For each task, find the 'best' set of tugboats by considering both travel time 
       and current base utilization to prevent early exhaustion of a specific base's capacity.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    
    solution = problem_state['current_solution']
    routes = solution.routes
    task_tugboats = solution.task_tugboats
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current base utilization
    # Note: tug_base_map[k] is -1, -2, ...
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(routes):
        if len(route) > 0:
            b = tug_base_map[k]
            base_usage[b] += 1

    # 4. Scoring tasks: Priority to tight windows and high HP
    def get_task_score(t_id):
        idx = t_id - 1
        window_size = tw_upper[idx] - tw_lower[idx]
        # Smaller window and larger HP requirement = higher priority
        return (window_size / 24.0) - (task_min_hp[idx] / 5000.0)

    uncompleted_tasks.sort(key=get_task_score)

    # 5. Try to schedule the best task
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Calculate arrival time and fuel
            route = routes[k]
            b_id = tug_base_map[k]
            
            # Check base capacity if tugboat is not yet used
            if len(route) == 0:
                if base_usage[b_id] >= base_cap[abs(b_id)-1]:
                    continue
                last_node = str(b_id)
                current_time = 0.0
            else:
                last_node = str(route[-1])
                current_time = solution.task_start_times[route[-1]] + service_time[route[-1]-1]
            
            travel_key = f"{last_node}_{task_id}"
            if travel_key in time_matrix:
                arrival_time = current_time + time_matrix[travel_key]
                earliest_start = max(arrival_time, tw_lower[idx])
                
                if earliest_start <= tw_upper[idx]:
                    # Check return to base (feasibility check)
                    return_key = f"{task_id}_{num_tasks + abs(b_id)}"
                    if return_key in time_matrix:
                        # Simple fuel check proxy (simplified for heuristic speed)
                        candidates.append({
                            'id': k,
                            'start': earliest_start,
                            'hp': tug_hp[k],
                            'base_id': b_id,
                            'is_new': len(route) == 0
                        })
        
        # Try to find a synergy group of tugboats
        if not candidates:
            continue
            
        # Sort candidates by earliest start time and base balance
        candidates.sort(key=lambda x: (x['start'], base_usage[x['base_id']]))
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        if current_hp >= req_hp:
            # Found a valid group!
            # Check if all can start at 'latest_start'
            valid_group = True
            for t_id in selected_tugs:
                # Re-check arrival for the synchronized start
                # (In this model, they must all be present to start)
                pass # Already implicitly handled by taking the max of starts
            
            if valid_group:
                # Append the task
                # We use AppendTaskOperator as it's cleaner for constructive steps
                operator = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                )
                return operator, algorithm_data

    # If no task can be added, return None
    return None, algorithm_data
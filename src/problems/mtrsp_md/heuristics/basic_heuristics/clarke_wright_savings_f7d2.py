import math

def clarke_wright_savings_f7d2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-Wright Savings for MTRSP-MB with strict feasibility checks.
    Ensures temporal, fuel, base capacity, and horsepower constraints are met.
    """
    # 1. Extract necessary data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    min_hp = problem_state['task_min_horsepower']
    max_tugs_req = problem_state['task_max_tugs']
    tug_base_map = problem_state['tugboat_base_assignment']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]

    if not uncompleted_tasks:
        return None, algorithm_data

    def get_tugboat_state(k):
        """Calculates current time, current fuel used, and current node of tugboat k."""
        route = current_sol.routes[k]
        base_id = tug_base_map[k]
        curr_fuel = 0.0
        
        if not route:
            return 0.0, 0.0, base_id
        
        curr_node = base_id
        curr_time = 0.0
        
        for i, task_id in enumerate(route):
            # Travel to task
            travel_key = f"{curr_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 0.0)
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_lower[task_id-1])
            
            # Fuel: travel + service
            curr_fuel += travel_time * beta[k] * tug_hp[k]
            curr_fuel += task_duration[task_id-1] * alpha[k] * tug_hp[k]
            
            curr_time = start_time + task_duration[task_id-1]
            curr_node = task_id
            
        return curr_time, curr_fuel, curr_node

    # 2. Heuristic logic: Try to find a feasible assignment
    # We prioritize tasks by their earliest start time (urgency)
    sorted_uncompleted = sorted(uncompleted_tasks, key=lambda x: task_tw_lower[x-1])

    for task_id in sorted_uncompleted:
        # Check Base Capacity for new routes
        base_counts = {}
        for k in range(num_tugboats):
            if current_sol.routes[k]:
                b = tug_base_map[k]
                base_counts[b] = base_counts.get(b, 0) + 1

        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            dest_node = num_tasks + abs(base_id)
            
            # If boat is not used, check base capacity
            if not current_sol.routes[k]:
                if base_counts.get(base_id, 0) >= base_cap[abs(base_id)-1]:
                    continue
            
            curr_time, curr_fuel, curr_node = get_tugboat_state(k)
            
            # Time feasibility
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_lower[task_id-1])
            
            if start_time > task_tw_upper[task_id-1]: continue
            if start_time + task_duration[task_id-1] > planning_horizon: continue
            
            # Return to base feasibility (mandatory)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            return_travel_time = time_matrix[return_key]
            if start_time + task_duration[task_id-1] + return_travel_time > planning_horizon: continue
            
            # Fuel feasibility
            fuel_needed = (travel_time * beta[k] * tug_hp[k]) + \
                          (task_duration[task_id-1] * alpha[k] * tug_hp[k]) + \
                          (return_travel_time * beta[k] * tug_hp[k])
            
            if curr_fuel + fuel_needed > fuel_cap[k]: continue
            
            candidates.append({
                'k': k,
                'start_time': start_time,
                'hp': tug_hp[k]
            })
            
        # Try to satisfy HP requirement with available candidates
        if not candidates: continue
        
        # Sort candidates by HP descending to minimize number of tugboats
        candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_ks = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_ks.append(cand['k'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= min_hp[task_id-1]:
                break
            if len(selected_ks) >= max_tugs_req[task_id-1]:
                break
        
        if current_hp >= min_hp[task_id-1]:
            # Feasible assignment found!
            # Use AppendTaskOperator for the set of tugboats
            from typing import List, Union
            # Note: In a real hyper-heuristic, we return one operator at a time
            return AppendTaskOperator(tugboat_ids=selected_ks, task_id=task_id, start_time=latest_start), algorithm_data

    return None, algorithm_data
import math
import random

def clarke_wright_savings_a8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings-inspired heuristic adapted for Multi-Base Tugboat Routing.
    Logic:
    1. Identify unserved tasks and calculate potential 'savings' for linking task pairs.
    2. Savings(i, j) = Time(Base, j) + Time(i, Base) - Time(i, j).
    3. Filter savings by time window feasibility and multi-base compatibility.
    4. Attempt to insert the best-saving pair into existing routes or start new routes.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    base_assignment = problem_state['tugboat_base_assignment']
    
    current_sol = problem_state['current_solution']
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Calculate Savings for pairs of unserved tasks
    # For multi-base, we use the average savings across all bases or the nearest base
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # Simple savings formula: d(Base, j) + d(i, Base) - d(i, j)
            # Using base -1 as a reference for the heuristic estimate
            key_base_j = f"-1_{j}"
            key_i_base = f"{i}_{num_tasks+1}"
            key_i_j = f"{i}_{j}"
            
            if all(k in time_matrix for k in [key_base_j, key_i_base, key_i_j]):
                s_val = time_matrix[key_base_j] + time_matrix[key_i_base] - time_matrix[key_i_j]
                if s_val > 0:
                    savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 3. Select the best saving pair or a random unserved task if no savings found
    target_task = None
    target_tugboats = []
    target_start_time = 0.0
    
    # Try to find a feasible assignment based on savings
    found_assignment = False
    
    # Candidates: either the 'j' in the best saving (i, j) or just unserved tasks
    candidate_tasks = [s[2] for s in savings[:10]] + unserved_tasks
    random.shuffle(candidate_tasks)

    for task_id in candidate_tasks:
        # Check horsepower and tugboat availability
        required_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        # Find available tugboats that can reach the task within time windows
        eligible_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_idx = base_assignment[k] # e.g., -1
            
            # Determine last location and end time
            if not route:
                last_loc = base_idx
                current_time = 0.0
            else:
                last_loc = route[-1]
                current_time = current_sol.task_start_times[last_loc] + serv_time[last_loc-1]
            
            travel_key = f"{last_loc}_{task_id}"
            if travel_key in time_matrix:
                arrival_time = current_time + time_matrix[travel_key]
                if arrival_time <= tw_upper[task_id-1]:
                    start_time = max(arrival_time, tw_lower[task_id-1])
                    # Simple fuel check (heuristic): check if it can return to base
                    return_key = f"{task_id}_{num_tasks + abs(base_idx)}"
                    if return_key in time_matrix:
                        eligible_tugs.append((k, start_time, tug_hp[k]))

        # Sort tugboats by horsepower (descending) to meet requirement with fewer vessels
        eligible_tugs.sort(key=lambda x: x[2], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for k_id, st_time, hp in eligible_tugs:
            selected_tugs.append(k_id)
            current_hp += hp
            latest_arrival = max(latest_arrival, st_time)
            if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
                target_task = task_id
                target_tugboats = selected_tugs
                target_start_time = latest_arrival
                found_assignment = True
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        if found_assignment:
            break

    if not found_assignment:
        return None, algorithm_data

    # 4. Return AppendTaskOperator for the selected task and tugboats
    from __main__ import AppendTaskOperator
    operator = AppendTaskOperator(tugboat_ids=target_tugboats, task_id=target_task, start_time=target_start_time)
    
    return operator, algorithm_data
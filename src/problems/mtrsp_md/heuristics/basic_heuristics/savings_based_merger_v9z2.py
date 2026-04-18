import math
from typing import List, Dict, Union, Tuple

def savings_based_merger_v9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Savings-based constructive heuristic for MTRSP-MB.
    Focuses on global transit efficiency by evaluating 'savings' of task sequences.
    """
    # 1. Extract problem constraints and data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # S[i][j] = d(Base, i) + d(j, Base) - d(i, j)
    # We use a simplified version: d(i_exit, j_entrance)
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # Use a representative base (Base -1) for relative savings calculation
            base_node = -1
            dest_node = num_tasks + 1
            
            d_base_i = time_matrix.get(f"{base_node}_{i}", 10.0)
            d_j_base = time_matrix.get(f"{j}_{num_tasks + 1}", 10.0)
            d_i_j = time_matrix.get(f"{i}_{j}", 100.0)
            
            # Saving is the reduction in travel time by linking i -> j
            val = d_base_i + d_j_base - d_i_j
            if val > 0:
                savings.append((val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to insert/append tasks based on savings or priority
    # To ensure diversity, if no high-saving pairs are feasible, we try individual tasks
    target_task = None
    target_tugboats = []
    target_start_time = 0.0

    # Try to find a feasible assignment for the best task in ranked savings
    potential_tasks = [s[1] for s in savings] + unserved_tasks
    
    for task_id in potential_tasks:
        # Check HP requirements
        required_hp = task_min_hp[task_id - 1]
        max_tugs_allowed = task_max_tugs[task_id - 1]
        
        # Find available tugboats and their current end-of-route status
        eligible_tugs = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            # Determine current location and time
            if not route:
                curr_loc = base_id
                curr_time = 0.0
            else:
                last_task = route[-1]
                curr_loc = last_task
                curr_time = current_sol.task_start_times[last_task] + duration[last_task-1]
            
            # Travel time to new task
            travel_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = curr_time + travel_time
            
            # Feasibility Check: Time Window
            earliest = tw_lower[task_id - 1]
            latest = tw_upper[task_id - 1]
            
            if arrival_time <= latest:
                start_time = max(arrival_time, earliest)
                # Check fuel (Heuristic check: simple distance sum)
                # In real execution, AppendTaskOperator handles the structure; 
                # here we just filter obvious infeasibilities
                dist_to_base = time_matrix.get(f"{task_id}_{num_tasks + abs(base_id)}", 5.0)
                if start_time + duration[task_id-1] + dist_to_base <= problem_state['planning_horizon']:
                    eligible_tugs.append({
                        'id': k,
                        'hp': tug_hp[k],
                        'start_time': start_time
                    })
        
        # Try to form a coalition to meet HP
        eligible_tugs.sort(key=lambda x: x['hp'], reverse=True)
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in eligible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['start_time'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_tugs_allowed:
                    target_task = task_id
                    target_tugboats = selected_tugs
                    target_start_time = latest_arrival
                    break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        if target_task:
            break

    if target_task and target_tugboats:
        op = AppendTaskOperator(
            tugboat_ids=target_tugboats,
            task_id=target_task,
            start_time=target_start_time
        )
        return op, algorithm_data

    return None, algorithm_data
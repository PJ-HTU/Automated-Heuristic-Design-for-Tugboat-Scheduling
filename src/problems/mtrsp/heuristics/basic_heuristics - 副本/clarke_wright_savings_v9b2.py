from src.problems.mtrsp.components import AppendTaskOperator, Solution
import math

def clarke_wright_savings_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings heuristic adapted for MTRSP.
    Focuses on transit fuel reduction by maximizing 'savings' between task pairs.
    """
    # 1. Initialization and Input Extraction
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data

    # 2. Calculate Savings: S(i, j) = d(0, i) + d(j, n+1) - d(i, j)
    # This represents the travel time saved by going i -> j directly vs (i -> depot) + (depot -> j)
    savings = []
    depot_end = str(num_tasks + 1)
    
    for i in range(1, num_tasks + 1):
        for j in range(1, num_tasks + 1):
            if i == j: continue
            
            key_0_i = f"0_{i}"
            key_j_end = f"{j}_{depot_end}"
            key_i_j = f"{i}_{j}"
            
            if all(k in time_matrix for k in [key_0_i, key_j_end, key_i_j]):
                s_val = time_matrix[key_0_i] + time_matrix[key_j_end] - time_matrix[key_i_j]
                if s_val > 0:
                    savings.append(((i, j), s_val))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[1], reverse=True)

    # 3. Task Slot Management
    # Since tasks might need multiple tugs, we look for the best task to append
    # that has high 'savings' relative to the current tail of our routes.
    best_op = None
    
    # Get current states of all tugboats
    tug_states = [problem_state['get_tugboat_state'](k) for k in range(num_tugs)]
    
    # Strategy: Look for the highest saving link (i, j) where i is the current location 
    # of a tugboat and j is an unassigned task.
    for (i, j), s_score in savings:
        if j not in unassigned:
            continue
            
        # Find tugboats currently at location i
        for k_idx, state in enumerate(tug_states):
            if state['current_location'] == i:
                # Check feasibility for tugboat k to perform task j
                arr_time = problem_state['compute_arrival_time'](k_idx, j)
                win_low = problem_state['task_time_window_lower'][j-1]
                win_high = problem_state['task_time_window_upper'][j-1]
                
                start_time = max(arr_time, win_low)
                
                if start_time <= win_high:
                    # Check fuel constraints
                    temp_op = AppendTaskOperator(tugboat_ids=k_idx, task_id=j, start_time=start_time)
                    temp_sol = temp_op.run(problem_state['current_solution'])
                    
                    if problem_state['validation_solution'](temp_sol):
                        return temp_op, algorithm_data

    # 4. Fallback: If no high-savings links are feasible, start a new route with 
    # the unassigned task that is closest to the depot (C-W initialization logic)
    best_dist = float('inf')
    fallback_task = None
    fallback_tug = None
    fallback_time = 0.0

    for tid in unassigned:
        dist_to_depot = time_matrix.get(f"0_{tid}", 999.0)
        if dist_to_depot < best_dist:
            # Try to find any tugboat that can take it
            for k_idx in range(num_tugs):
                if tug_states[k_idx]['current_location'] == 0:
                    arr_time = problem_state['compute_arrival_time'](k_idx, tid)
                    start_time = max(arr_time, problem_state['task_time_window_lower'][tid-1])
                    if start_time <= problem_state['task_time_window_upper'][tid-1]:
                        best_dist = dist_to_depot
                        fallback_task = tid
                        fallback_tug = k_idx
                        fallback_time = start_time
                        break
    
    if fallback_task is not None:
        return AppendTaskOperator(tugboat_ids=fallback_tug, task_id=fallback_task, start_time=fallback_time), algorithm_data

    return None, algorithm_data
from src.problems.mtrsp.components import *
import math

def spatial_savings_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Clarke-Wright Savings inspired heuristic for MTRSP.
    Focuses on spatial clustering by identifying pairs of tasks that, when sequenced, 
    maximize travel time savings compared to returning to the depot.
    """
    current_sol = problem_state['current_solution']
    unassigned = problem_state.get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Identify active routes and their last tasks
    # savings logic: Saving = Time(i, Depot) + Time(Depot, j) - Time(i, j)
    # We look for the best unassigned task 'j' to append to an existing route's last task 'i'
    
    best_saving = -float('inf')
    best_op = None
    
    # 1. Try to initialize a new route if possible for an unassigned task
    # (Base case to ensure we can start assignments)
    if not current_sol.task_tugboats:
        for task_id in unassigned:
            # Try simplest tugboat assignment (cheapest/smallest that fits HP)
            for k in range(num_tugs):
                if problem_state['tugboat_horsepower'][k] >= problem_state['task_min_horsepower'][task_id-1]:
                    arr_time = problem_state.compute_arrival_time(k, task_id, current_sol)
                    start_time = max(arr_time, problem_state['task_time_window_lower'][task_id-1])
                    if start_time <= problem_state['task_time_window_upper'][task_id-1]:
                        return AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=start_time), algorithm_data

    # 2. Savings logic for appending to existing routes
    for k in range(num_tugs):
        tug_state = problem_state.get_tugboat_state(k, current_sol)
        last_task = tug_state['current_location']
        
        if last_task == 0: # Tugboat is at depot
            continue
            
        finish_time = tug_state['current_time']
        
        for task_j in unassigned:
            # Calculate Savings: t_{i, n+1} + t_{0, j} - t_{i, j}
            key_return = f"{last_task}_{num_tasks + 1}"
            key_out = f"0_{task_j}"
            key_direct = f"{last_task}_{task_j}"
            
            t_return = time_matrix.get(key_return, 0.0)
            t_out = time_matrix.get(key_out, 0.0)
            t_direct = time_matrix.get(key_direct, 999.0)
            
            saving = t_return + t_out - t_direct
            
            if saving > best_saving:
                # Check feasibility for this tugboat
                arr_time = finish_time + t_direct
                start_time = max(arr_time, problem_state['task_time_window_lower'][task_j-1])
                
                # Basic constraints: Time Window and HP
                if start_time <= problem_state['task_time_window_upper'][task_j-1]:
                    # Check if this tugboat alone or with others can satisfy HP
                    # For simplicity in this heuristic, we check if tug k can lead the service
                    if problem_state['tugboat_horsepower'][k] >= problem_state['task_min_horsepower'][task_j-1]:
                        best_saving = saving
                        best_op = AppendTaskOperator(tugboat_ids=k, task_id=task_j, start_time=start_time)
                    else:
                        # Try collaborative: find another available tugboat to join k
                        # This is a basic spatial-collaborative merge
                        needed_hp = problem_state['task_min_horsepower'][task_j-1] - problem_state['tugboat_horsepower'][k]
                        for k2 in range(num_tugs):
                            if k2 == k: continue
                            if problem_state['tugboat_horsepower'][k2] >= needed_hp:
                                k2_state = problem_state.get_tugboat_state(k2, current_sol)
                                k2_arr = problem_state.compute_arrival_time(k2, task_j, current_sol)
                                collab_start = max(start_time, k2_arr)
                                if collab_start <= problem_state['task_time_window_upper'][task_j-1]:
                                    best_saving = saving
                                    best_op = AppendTaskOperator(tugboat_ids=[k, k2], task_id=task_j, start_time=collab_start)
                                    break

    return best_op, algorithm_data
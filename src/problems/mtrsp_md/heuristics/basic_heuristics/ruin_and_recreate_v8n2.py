import random
import math

def ruin_and_recreate_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate heuristic. 
    Strategy: 
    1. Ruin: Randomly remove a fraction of tasks from the current solution.
    2. Recreate: Attempt to reinsert unassigned tasks using a lookup for feasible insertions.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    task_service_time = problem_state['task_service_time']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    
    # 1. Ruin Phase: Identify tasks to remove
    completed_tasks = list(current_sol.task_tugboats.keys())
    # Remove roughly 20% of completed tasks, or at least 1 if any exist
    num_to_remove = max(1, int(len(completed_tasks) * 0.2)) if completed_tasks else 0
    tasks_to_remove = random.sample(completed_tasks, num_to_remove) if completed_tasks else []
    
    # 2. Identify all unassigned tasks (original unassigned + ruined)
    all_unassigned = [i for i in range(1, num_tasks + 1) if i not in current_sol.task_tugboats or i in tasks_to_remove]
    random.shuffle(all_unassigned)
    
    # 3. Create a candidate operator (InsertTaskOperator)
    # Since we need to return an Operator, we look for the first feasible insertion 
    # for any unassigned task into the existing routes (after conceptually removing the ruined ones).
    # Note: For simplicity and to ensure validity in a single operator step, 
    # we look for a task that can be inserted into the CURRENT solution's gaps.
    
    for task_id in all_unassigned:
        # Task parameters (0-indexed adjustment if necessary, assuming tasks are 1-indexed)
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Find tugboats that could potentially serve this task based on HP
        # For this heuristic, we try to find a single powerful tugboat or a pair
        for tug_id, route in enumerate(current_sol.routes):
            if task_id in route: continue # Skip if already in this tug's route
            
            home_base = tug_base[tug_id]
            dest_node = num_tasks + abs(home_base)
            
            # Check positions in route
            for pos in range(len(route) + 1):
                # Calculate arrival time at task_id
                if pos == 0:
                    prev_node = home_base
                    current_time = 0.0
                else:
                    prev_node = route[pos-1]
                    current_time = current_sol.task_start_times[prev_node] + task_service_time[prev_node-1]
                
                travel_key = f"{prev_node}_{task_id}"
                if travel_key not in time_matrix: continue
                
                arrival_time = current_time + time_matrix[travel_key]
                start_time = max(arrival_time, task_tw_lower[idx])
                
                # Check Time Window and Planning Horizon
                if start_time > task_tw_upper[idx]: continue
                if start_time + task_service_time[idx] > problem_state['planning_horizon']: continue
                
                # Check compatibility with next node in route
                if pos < len(route):
                    next_node = route[pos]
                    next_travel_key = f"{task_id}_{next_node}"
                    if next_travel_key not in time_matrix: continue
                    if start_time + task_service_time[idx] + time_matrix[next_travel_key] > current_sol.task_start_times[next_node]:
                        continue
                else:
                    # Check return to base
                    return_key = f"{task_id}_{dest_node}"
                    if return_key not in time_matrix: continue
                
                # Check if this tugboat alone satisfies HP or if we can pair it (simplified to single tug here)
                if tug_hp[tug_id] >= required_hp:
                    # Found a feasible insertion!
                    from operator_library import InsertTaskOperator
                    op = InsertTaskOperator(tugboat_ids=[tug_id], task_id=task_id, positions=[pos], start_time=start_time)
                    return op, algorithm_data

    # If no insertion found, return a dummy/no-op or simply Append to an empty tugboat
    for task_id in all_unassigned:
        idx = task_id - 1
        for tug_id, route in enumerate(current_sol.routes):
            if not route: # Empty tugboat
                home_base = tug_base[tug_id]
                travel_key = f"{home_base}_{task_id}"
                if travel_key in time_matrix:
                    arr = time_matrix[travel_key]
                    start = max(arr, task_tw_lower[idx])
                    if start <= task_tw_upper[idx] and tug_hp[tug_id] >= task_min_hp[idx]:
                        from operator_library import AppendTaskOperator
                        return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_id, start_time=start), algorithm_data

    # Fallback: No feasible operator found in this iteration
    return None, algorithm_data
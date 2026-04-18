import random
import math

def ruin_and_recreate_v9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic:
    1. Ruin: Randomly removes a percentage of tasks from the current solution.
    2. Recreate: Attempts to re-insert the removed tasks into the best available positions across all valid tugboat routes.
    """
    # 1. Initialization and Data Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    task_tugboats = current_sol.task_tugboats
    routes = current_sol.routes
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tugboat_base_assignment = current_sol.tugboat_base_assignment
    
    # 2. Ruin Phase: Select tasks to remove
    completed_tasks = list(task_tugboats.keys())
    if not completed_tasks:
        # If solution is empty, fallback to a simple task selection
        uncompleted = [i for i in range(1, num_tasks + 1) if i not in task_tugboats]
        if not uncompleted: return None, algorithm_data
        target_task = random.choice(uncompleted)
        # Attempt simple append to a valid tugboat
        for k in range(problem_state['num_tugboats']):
            # Basic feasibility check
            if tug_hp[k] >= task_min_hp[target_task-1]:
                return AppendTaskOperator(k, target_task, problem_state['task_time_window_lower'][target_task-1]), algorithm_data
        return None, algorithm_data

    # Ruin size: 10-30% of completed tasks
    ruin_count = max(1, int(len(completed_tasks) * 0.2))
    tasks_to_remove = random.sample(completed_tasks, ruin_count)
    
    # 3. Recreate Phase: Find a task to re-insert (from the removed or uncompleted pool)
    # We focus on one task at a time to return a single Operator
    all_eligible_tasks = tasks_to_remove + [i for i in range(1, num_tasks + 1) if i not in task_tugboats]
    random.shuffle(all_eligible_tasks)
    
    best_op = None
    min_additional_fuel = float('inf')

    for task_id in all_eligible_tasks:
        idx = task_id - 1
        tw_low = problem_state['task_time_window_lower'][idx]
        tw_high = problem_state['task_time_window_upper'][idx]
        req_hp = task_min_hp[idx]
        
        # Search for a single tugboat that can satisfy the requirement (simplification for operator return)
        for k in range(problem_state['num_tugboats']):
            if tug_hp[k] < req_hp:
                continue
            
            # For each possible insertion position in tugboat k's route
            curr_route = routes[k]
            for p in range(len(curr_route) + 1):
                # Calculate arrival time
                base_id = tugboat_base_assignment[k]
                prev_node = base_id if p == 0 else curr_route[p-1]
                
                travel_key = f"{prev_node}_{task_id}"
                if travel_key not in time_matrix: continue
                
                # Check timing
                if p == 0:
                    arr_time = time_matrix[travel_key]
                else:
                    # Very rough estimate for start time propagation
                    prev_start = current_sol.task_start_times.get(prev_node, 0)
                    arr_time = prev_start + problem_state['task_service_time'][prev_node-1] + time_matrix[travel_key]
                
                start_time = max(arr_time, tw_low)
                
                if start_time <= tw_high:
                    # Calculate a simple "cost" (travel distance)
                    cost = time_matrix[travel_key]
                    if cost < min_additional_fuel:
                        min_additional_fuel = cost
                        best_op = InsertTaskOperator(k, task_id, p, start_time)
        
        if best_op: break # Found a valid re-insertion

    return best_op, algorithm_data
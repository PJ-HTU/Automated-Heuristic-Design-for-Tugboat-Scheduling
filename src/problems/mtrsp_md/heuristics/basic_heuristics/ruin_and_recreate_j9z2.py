import random
import math

def ruin_and_recreate_j9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic (LNS). 
    Identifies a cluster of tasks to remove based on geographic proximity and 
    attempts to re-insert them into better positions.
    """
    input_data = problem_state
    current_sol = input_data['current_solution']
    num_tasks = input_data['num_tasks']
    time_matrix = input_data['time_matrix']
    
    # 1. Ruin Phase: Select tasks to remove
    # If no tasks are completed, we can't ruin; return a dummy or shift to constructive logic
    completed_tasks = list(current_sol.task_tugboats.keys())
    if not completed_tasks:
        # Fallback: if empty, try a simple random insertion for the first task
        target_task = random.randint(1, num_tasks)
        # Try to find a tugboat k that can reach it
        for k in range(input_data['num_tugboats']):
            base_id = current_sol.tugboat_base_assignment[k]
            key = f"{base_id}_{target_task}"
            if key in time_matrix:
                start_time = max(input_data['task_time_window_lower'][target_task-1], time_matrix[key])
                if start_time <= input_data['task_time_window_upper'][target_task-1]:
                    return AppendTaskOperator(k, target_task, start_time), algorithm_data
        return None, algorithm_data

    # Select a seed task from completed tasks to ruin its neighborhood
    seed_task = random.choice(completed_tasks)
    
    # Calculate "distance" to other completed tasks to find a cluster
    # (Using time_matrix as distance proxy)
    related_tasks = []
    for t in completed_tasks:
        if t == seed_task: continue
        # Average of i_j and j_i
        d1 = time_matrix.get(f"{seed_task}_{t}", 100.0)
        d2 = time_matrix.get(f"{t}_{seed_task}", 100.0)
        related_tasks.append((t, min(d1, d2)))
    
    related_tasks.sort(key=lambda x: x[1])
    
    # Define ruin size (e.g., 20% of completed tasks)
    ruin_size = max(1, int(len(completed_tasks) * 0.2))
    tasks_to_remove = [seed_task] + [t for t, d in related_tasks[:ruin_size-1]]
    
    # 2. Recreate Phase: Attempt to re-insert one of the removed tasks elsewhere
    # In a pure LNS, we'd rebuild the whole set, but the operator-based framework 
    # usually expects one atomic change. We will pick a removed task and find 
    # a new insertion point that satisfies constraints.
    
    target_task = random.choice(tasks_to_remove)
    
    # Filter potential tugboats by horsepower
    req_hp = input_data['task_min_horsepower'][target_task-1]
    potential_tugs = [k for k in range(input_data['num_tugboats']) 
                      if input_data['tugboat_horsepower'][k] >= req_hp]
    
    if not potential_tugs:
        return None, algorithm_data
    
    random.shuffle(potential_tugs)
    
    for k in potential_tugs:
        route = current_sol.routes[k]
        base_id = current_sol.tugboat_base_assignment[k]
        
        # Try all insertion positions in the selected tugboat's route
        for pos in range(len(route) + 1):
            # Calculate arrival time at target_task
            if pos == 0:
                prev_node = base_id
                ready_time = 0.0
            else:
                prev_node = route[pos-1]
                ready_time = current_sol.task_start_times[prev_node] + input_data['task_service_time'][prev_node-1]
            
            travel_key = f"{prev_node}_{target_task}"
            if travel_key not in time_matrix: continue
            
            arrival_time = ready_time + time_matrix[travel_key]
            start_time = max(arrival_time, input_data['task_time_window_lower'][target_task-1])
            
            # Check time window
            if start_time > input_data['task_time_window_upper'][target_task-1]:
                continue
            
            # Check return trip to base destination node (n-b)
            next_node_in_route = route[pos] if pos < len(route) else (input_data['num_tasks'] - base_id)
            travel_to_next_key = f"{target_task}_{next_node_in_route}"
            if travel_to_next_key not in time_matrix: continue
            
            # Simple check for the immediate next task/destination
            finish_time = start_time + input_data['task_service_time'][target_task-1]
            if finish_time + time_matrix[travel_to_next_key] > input_data['planning_horizon']:
                continue
            
            # If we reach here, we found a feasible re-insertion
            return InsertTaskOperator(k, target_task, pos, start_time), algorithm_data

    return None, algorithm_data
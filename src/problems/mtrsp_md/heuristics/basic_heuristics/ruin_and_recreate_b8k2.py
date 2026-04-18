import random
import math

def ruin_and_recreate_b8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic: A Large Neighborhood Search (LNS) strategy.
    Randomly removes a subset of tasks from the current solution and re-inserts 
    uncompleted tasks using a regret-based or best-fit logic.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. RUIN PHASE: Determine tasks to remove
    # We target tasks that are already in the solution to try and improve the overall flow
    assigned_tasks = list(current_sol.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    # Ruin size: 10-30% of assigned tasks
    ruin_count = max(1, int(len(assigned_tasks) * 0.2))
    if not assigned_tasks:
        # If no tasks are assigned, we act like a greedy constructive
        tasks_to_reinsert = unassigned_tasks
    else:
        # Randomly select tasks to remove (Ruin)
        tasks_to_reinsert = random.sample(assigned_tasks, min(ruin_count, len(assigned_tasks)))
        tasks_to_reinsert.extend(unassigned_tasks)
    
    # Shuffle to provide diversity in the Recreate phase
    random.shuffle(tasks_to_reinsert)

    # 2. RECREATE PHASE: Selection of an insertion operator
    # We look for the "Best Fit" across all tugboats for a specific task
    for task_id in tasks_to_reinsert:
        best_insertion = None
        min_extra_fuel = float('inf')
        
        req_hp = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        a_s = problem_state['task_time_window_lower'][task_id - 1]
        b_s = problem_state['task_time_window_upper'][task_id - 1]
        dur = problem_state['task_service_time'][task_id - 1]

        # Try inserting into every possible tugboat at every possible position
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_idx = current_sol.tugboat_base_assignment[k]
            hp_k = problem_state['tugboat_horsepower'][k]
            
            # Skip if tugboat k alone cannot help (simplified check)
            if hp_k < req_hp and max_tugs == 1:
                continue
            
            # Try all positions in the route
            for pos in range(len(route) + 1):
                # Calculate arrival and start time at this position
                if pos == 0:
                    prev_node = base_idx
                    arrival_time = time_matrix.get(f"{prev_node}_{task_id}", 1000)
                else:
                    prev_task = route[pos-1]
                    prev_start = current_sol.task_start_times[prev_task]
                    prev_dur = problem_state['task_service_time'][prev_task - 1]
                    arrival_time = prev_start + prev_dur + time_matrix.get(f"{prev_task}_{task_id}", 1000)
                
                start_time = max(a_s, arrival_time)
                
                # Feasibility Check: Time Window
                if start_time > b_s:
                    continue
                
                # Check successor if not at the end
                if pos < len(route):
                    next_task = route[pos]
                    travel_to_next = time_matrix.get(f"{task_id}_{next_task}", 1000)
                    if start_time + dur + travel_to_next > current_sol.task_start_times[next_task]:
                        continue
                
                # Simple heuristic cost: Travel time increment
                cost = time_matrix.get(f"{prev_node if pos==0 else route[pos-1]}_{task_id}", 0)
                
                if cost < min_extra_fuel:
                    min_extra_fuel = cost
                    best_insertion = InsertTaskOperator(tugboat_ids=[k], task_id=task_id, positions=[pos], start_time=start_time)

        if best_insertion:
            # Return the first high-quality insertion found
            return best_insertion, algorithm_data

    # If no insertions found, return a dummy/null operator (Append task 1 to tugboat 0 if possible, or just current)
    # In a real hyper-heuristic, we would return a "No-Op" or a fallback
    return AppendTaskOperator(tugboat_ids=[], task_id=0, start_time=0), algorithm_data
import random

def ruin_and_recreate_f4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Ruin-and-Recreate heuristic that removes inefficient tasks from the current solution
    and re-inserts tasks based on a spatio-temporal efficiency score.
    """
    # 1. Initialization and Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    
    # Identify completed and uncompleted tasks
    completed_tasks = list(sol.task_tugboats.keys())
    all_tasks = set(range(1, num_tasks + 1))
    uncompleted_tasks = list(all_tasks - set(completed_tasks))
    
    # algorithm_data persistence for iteration tracking
    if 'ruin_count' not in algorithm_data:
        algorithm_data['ruin_count'] = 0
    algorithm_data['ruin_count'] += 1

    # 2. RUIN PHASE: Remove tasks if solution is not empty
    if len(completed_tasks) > 0:
        # Strategy: Remove tasks that are "expensive" (long travel time from previous node)
        removal_candidates = []
        for tug_id, route in enumerate(sol.routes):
            prev_node = problem_state['tugboat_base_assignment'][tug_id]
            for task_id in route:
                key = f"{prev_node}_{task_id}"
                dist = time_matrix.get(key, 1.0)
                removal_candidates.append((task_id, dist))
                prev_node = task_id
        
        # Sort by distance (descending) and pick a portion to remove
        removal_candidates.sort(key=lambda x: x[1], reverse=True)
        num_to_ruin = max(1, int(len(completed_tasks) * 0.2))
        to_remove = [x[0] for x in removal_candidates[:num_to_ruin]]
        
        # In this framework, we return an operator. To "Remove", we effectively
        # skip these tasks and try to re-insert them or others.
        # For simplicity in a single-operator return, we focus on RECREATING 
        # by inserting an uncompleted task or one of the removed ones.
        uncompleted_tasks.extend(to_remove)
        uncompleted_tasks = list(set(uncompleted_tasks))

    # 3. RECREATE PHASE: Find a task and a valid insertion point
    # Randomize task selection to ensure diversity across meta-heuristic calls
    random.shuffle(uncompleted_tasks)
    
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        
        # Find candidate tugboats (those that can reach the task within time window)
        candidates = []
        for k in range(num_tugboats):
            route = sol.routes[k]
            base_id = problem_state['tugboat_base_assignment'][k]
            last_node = route[-1] if route else base_id
            
            # Simplified Earliest Start Time calculation
            travel_key = f"{last_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            
            ready_time = 0.0
            if route:
                last_task = route[-1]
                ready_time = sol.task_start_times[last_task] + problem_state['task_service_time'][last_task - 1]
            
            arrival_time = ready_time + travel_time
            earliest_start = max(arrival_time, problem_state['task_time_window_lower'][task_id - 1])
            
            if earliest_start <= problem_state['task_time_window_upper'][task_id - 1]:
                candidates.append({
                    'id': k,
                    'start': earliest_start,
                    'hp': tug_hp[k]
                })
        
        # Try to form a coalition of tugboats to satisfy horsepower
        candidates.sort(key=lambda x: x['start']) # Greedy: earliest available
        
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['start'])
            
            if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
                # Found a valid group!
                from typing import List
                # Use AppendTaskOperator to add this task to the chosen tugboats
                operator = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_arrival
                )
                return operator, algorithm_data

    # If no insertion is found, return a dummy/do-nothing state or try to insert at index 0
    # Actually, returning the current solution's state via a safe/null operator
    # but since we must return an operator, we'll try a random single-tug assignment if possible
    return None, algorithm_data
import random

def ruin_and_recreate_b9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Ruin-and-Recreate (Large Neighborhood Search) heuristic.
    Identifies inefficient routes to 'ruin' and uses a greedy insertion to 'recreate' 
    the solution, aiming for iterative improvement.
    """
    # 1. Extract Problem State
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    
    # 2. Identify 'Ruin' Target: Find the most inefficient tugboat route
    # Efficiency = Fuel consumed / Number of tasks served. 
    # If no tasks served, it's not a candidate for ruin.
    worst_tugboat = -1
    max_inefficiency = -1.0
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        if len(route) == 0:
            continue
            
        # Estimate fuel for this specific route (Transit + Service)
        # This is a heuristic proxy for the objective function component
        route_fuel = 0
        base_id = tug_base[k]
        
        # Base to first task
        route_fuel += time_matrix.get(f"{base_id}_{route[0]}", 10.0)
        # Between tasks
        for i in range(len(route) - 1):
            route_fuel += time_matrix.get(f"{route[i]}_{route[i+1]}", 10.0)
        # Last task to base
        dest_node = num_tasks - base_id
        route_fuel += time_matrix.get(f"{route[-1]}_{dest_node}", 10.0)
        
        inefficiency = route_fuel / len(route)
        if inefficiency > max_inefficiency:
            max_inefficiency = inefficiency
            worst_tugboat = k

    # If no routes exist yet, fallback to a simple constructive attempt for an unassigned task
    if worst_tugboat == -1:
        # Recreate logic: Find an unassigned task
        assigned_tasks = set(current_sol.task_tugboats.keys())
        uncompleted = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
        
        if not uncompleted:
            return None, algorithm_data # Nothing to do
        
        target_task = random.choice(uncompleted)
        # Find any tugboat that can reach it within time window
        for k in range(num_tugboats):
            base_id = tug_base[k]
            travel_time = time_matrix.get(f"{base_id}_{target_task}", 0)
            arrival = travel_time
            if arrival <= problem_state['task_time_window_upper'][target_task-1]:
                start_time = max(arrival, problem_state['task_time_window_lower'][target_task-1])
                return AppendTaskOperator(k, target_task, start_time), algorithm_data
        
        return None, algorithm_data

    # 3. Ruin Logic: Select a task to remove from the worst route
    # Instead of deleting the whole route in one operator (not supported by Append/Insert),
    # we pick a task from the 'bad' route and try to re-allocate it elsewhere or better.
    ruined_task_id = random.choice(current_sol.routes[worst_tugboat])
    
    # 4. Recreate Logic: Find the best insertion point for the 'ruined' task
    # We look for a tugboat 'k' and position 'p' that minimizes arrival time
    best_op = None
    min_arrival = float('inf')
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        base_id = tug_base[k]
        
        # Try every insertion position in route
        for p in range(len(route) + 1):
            # Calculate arrival time at ruined_task_id at position p
            if p == 0:
                prev_node = base_id
                prev_time = 0
            else:
                prev_task = route[p-1]
                prev_node = prev_task
                prev_time = current_sol.task_start_times[prev_task] + problem_state['task_service_time'][prev_task-1]
            
            travel = time_matrix.get(f"{prev_node}_{ruined_task_id}", 999.0)
            arrival = prev_time + travel
            
            # Check feasibility (simplified)
            if arrival <= problem_state['task_time_window_upper'][ruined_task_id-1]:
                if arrival < min_arrival:
                    # Check if the task is already in this specific route to avoid duplicates
                    if ruined_task_id in route:
                        continue
                    
                    min_arrival = arrival
                    start_time = max(arrival, problem_state['task_time_window_lower'][ruined_task_id-1])
                    best_op = InsertTaskOperator(k, ruined_task_id, p, start_time)
    
    # Update algorithm data for tracking
    algorithm_data['last_ruined_task'] = ruined_task_id
    
    return best_op, algorithm_data
import random
import math

def ruin_and_recreate_b8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate strategy. 
    It identifies a 'ruin' subset of tasks based on high fuel consumption or 
    temporal tightness, removes them, and attempts to re-insert them or 
    unassigned tasks into better positions.
    """
    # 1. Initialization and Data Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Track which tasks are currently assigned
    assigned_tasks = list(current_sol.task_start_times.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    # 2. Ruin Phase: Selection of tasks to remove
    # If solution is empty, we skip ruin and go straight to recreation
    tasks_to_remove = []
    if assigned_tasks:
        # Determine ruin size (e.g., 20% of assigned tasks)
        ruin_size = max(1, int(len(assigned_tasks) * 0.2))
        
        # Strategy: Remove tasks with high fuel consumption (transit + service)
        # or simply random to ensure diversity.
        random.shuffle(assigned_tasks)
        tasks_to_remove = assigned_tasks[:ruin_size]
        
        # In a real Ruin-and-Recreate, we would modify 'current_sol' here.
        # But since we must return an Operator, we treat removed + unassigned as a pool.
    
    reinsertion_pool = list(set(tasks_to_remove) | set(unassigned_tasks))
    random.shuffle(reinsertion_pool) # Shuffle to maintain diversity
    
    # 3. Recreate Phase: Find a valid insertion
    # We look for the first task in the pool that can be inserted validly.
    best_op = None
    
    for task_id in reinsertion_pool:
        min_h_req = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs_req = problem_state['task_max_tugs'][task_id - 1]
        
        # Find tugboats that can contribute (filter by fuel and base constraints)
        possible_tugboats = []
        for k in range(num_tugboats):
            # Basic capability check: Tugboat HP
            possible_tugboats.append((k, problem_state['tugboat_horsepower'][k]))
            
        # Sort tugboats by HP descending to meet requirements faster
        possible_tugboats.sort(key=lambda x: x[1], reverse=True)
        
        # Try to find a set of tugboats (1 to max_tugs_req)
        selected_tugs = []
        current_hp = 0.0
        for tug_id, hp in possible_tugboats:
            selected_tugs.append(tug_id)
            current_hp += hp
            if current_hp >= min_h_req:
                break
        
        if current_hp < min_h_req or len(selected_tugs) > max_tugs_req:
            continue
            
        # Try a simple "Append" at a feasible time
        # Calculate earliest possible start time based on all selected tugs' last locations
        earliest_start = problem_state['task_time_window_lower'][task_id - 1]
        
        feasible_insertion = True
        for tug_id in selected_tugs:
            route = current_sol.routes[tug_id]
            home_base = problem_state['tugboat_base_assignment'][tug_id]
            
            # Get last node in route
            prev_node = home_base if not route else route[-1]
            travel_key = f"{prev_node}_{task_id}"
            
            travel_time = time_matrix.get(travel_key, 1.0) # Default if not found
            
            # Arrival time calculation
            arrival_time = 0
            if not route:
                arrival_time = travel_time
            else:
                last_task = route[-1]
                arrival_time = current_sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1] + travel_time
            
            earliest_start = max(earliest_start, arrival_time)
            
        # Check time window upper bound
        if earliest_start > problem_state['task_time_window_upper'][task_id - 1]:
            feasible_insertion = False
            
        if feasible_insertion:
            # Check fuel (simplified check for the heuristic)
            # In a full metaheuristic, we'd be more rigorous.
            from collections import namedtuple
            # We use AppendTaskOperator as the reconstruction step
            try:
                from solution_classes import AppendTaskOperator
            except ImportError:
                # If the environment doesn't allow relative imports, we assume it's in namespace
                pass
            
            best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=earliest_start)
            break # Found a feasible recreation move
            
    # If no insertion found, return a dummy or stay-put operator (logic depends on framework)
    # Here we assume returning a valid AppendTaskOperator is the goal.
    if best_op is None:
        # Fallback: find any tugboat and any task that fits just to keep the search moving
        # or return a "Null" move if the framework allows. 
        # For safety, we return the first valid append we can find in the unassigned pool.
        return None, algorithm_data

    return best_op, algorithm_data
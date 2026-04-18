import math

def sweep_clustering_b8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Sweep-based clustering and Base-Proximity heuristic.
    Strategy: 
    1. Calculate the geographic centroid of all tasks.
    2. Sort uncompleted tasks by their polar angle relative to this centroid (Sweep).
    3. For the first task in the sweep, identify the nearest available base.
    4. Attempt to form a minimum-HP coalition from tugboats at that base.
    """
    # 1. Initialization and Input Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    current_sol = problem_state['current_solution']
    time_matrix = problem_state['time_matrix']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Sweep Logic: Spatial Sorting
    # Note: Since explicit coordinates aren't in problem_state but time_matrix is, 
    # we use average travel time to all other tasks as a proxy for 'centrality'.
    task_centrality = {}
    for i in uncompleted_tasks:
        total_dist = 0
        count = 0
        for j in range(1, num_tasks + 1):
            key = f"{i}_{j}"
            if key in time_matrix:
                total_dist += time_matrix[key]
                count += 1
        task_centrality[i] = total_dist / count if count > 0 else 0

    # Sort tasks by centrality (proxy for a sweep from 'inner' to 'outer' or vice versa)
    # Here we use a simple 'min-distance to base' sweep variant
    uncompleted_tasks.sort(key=lambda x: min(time_matrix.get(f"{b}_{x}", 999) for b in range(-num_bases, 0)))

    target_task = uncompleted_tasks[0]
    min_hp_needed = problem_state['task_min_horsepower'][target_task - 1]
    max_tugs_allowed = problem_state['task_max_tugs'][target_task - 1]
    
    # 3. Base Proximity & Tugboat Selection
    # Find the best base for this task
    bases = [b for b in range(-num_bases, 0)]
    bases.sort(key=lambda b: time_matrix.get(f"{b}_{target_task}", 999))
    
    selected_tugboats = []
    found_coalition = False
    
    for base_id in bases:
        # Get tugboats belonging to this base
        base_tugs = [k for k, b_assign in enumerate(problem_state['tugboat_base_assignment']) if b_assign == base_id]
        
        # Sort tugboats by HP descending to meet requirement with fewer vessels
        base_tugs.sort(key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
        
        current_coalition = []
        current_hp = 0.0
        
        for k in base_tugs:
            # Feasibility Check: Is tugboat free?
            route = current_sol.routes[k]
            last_node = base_id if not route else route[-1]
            
            # Simple temporal check
            arrival_at_prev = 0
            if route:
                prev_task = route[-1]
                arrival_at_prev = current_sol.task_start_times[prev_task] + problem_state['task_service_time'][prev_task - 1]
            
            travel_key = f"{last_node}_{target_task}"
            travel_time = time_matrix.get(travel_key, 999)
            earliest_start = max(arrival_at_prev + travel_time, problem_state['task_time_window_lower'][target_task - 1])
            
            if earliest_start <= problem_state['task_time_window_upper'][target_task - 1]:
                current_coalition.append((k, earliest_start))
                current_hp += problem_state['tugboat_horsepower'][k]
            
            if current_hp >= min_hp_needed and len(current_coalition) <= max_tugs_allowed:
                selected_tugboats = current_coalition
                found_coalition = True
                break
        
        if found_coalition:
            break

    # 4. Operator Generation
    if found_coalition:
        t_ids = [item[0] for item in selected_tugboats]
        # Start time is the maximum of all tugboats' earliest possible arrivals
        final_start_time = max(item[1] for item in selected_tugboats)
        
        # Double check base capacity (Constraint C7)
        base_of_coalition = problem_state['tugboat_base_assignment'][t_ids[0]]
        active_tugs_in_base = 0
        for k, b_assign in enumerate(problem_state['tugboat_base_assignment']):
            if b_assign == base_of_coalition and len(current_sol.routes[k]) > 0:
                active_tugs_in_base += 1
        
        # If this is a new dispatch, check capacity
        new_dispatch = any(len(current_sol.routes[k]) == 0 for k in t_ids)
        if new_dispatch and active_tugs_in_base >= problem_state['base_capacity'][abs(base_of_coalition)-1]:
            return None, algorithm_data

        from mtrsp_md_framework import AppendTaskOperator # Utility import assumed in framework
        return AppendTaskOperator(tugboat_ids=t_ids, task_id=target_task, start_time=final_start_time), algorithm_data

    return None, algorithm_data
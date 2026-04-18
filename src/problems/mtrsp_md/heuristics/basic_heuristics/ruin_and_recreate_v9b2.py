import random
import math

def ruin_and_recreate_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate (LNS) heuristic: Removes a cluster of tasks and re-inserts them
    optimally to improve the global solution structure.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    current_sol = problem_state['current_solution']
    time_matrix = problem_state['time_matrix']
    
    # Initialize algorithm data if empty
    if 'removed_count' not in algorithm_data:
        algorithm_data['removed_count'] = max(1, int(num_tasks * 0.2))
    
    # 2. RUIN PHASE: Radial/Relatedness Removal
    assigned_tasks = list(current_sol.task_tugboats.keys())
    if not assigned_tasks:
        return None, algorithm_data # Should fallback to constructive if empty
    
    # Pick a seed task to remove
    seed_task = random.choice(assigned_tasks)
    
    # Calculate relatedness (distance + time window overlap)
    relatedness = []
    for t_id in assigned_tasks:
        dist = time_matrix.get(f"{seed_task}_{t_id}", 1.0)
        tw_diff = abs(problem_state['task_time_window_lower'][seed_task-1] - 
                     problem_state['task_time_window_lower'][t_id-1])
        relatedness.append((t_id, dist + tw_diff))
    
    relatedness.sort(key=lambda x: x[1])
    tasks_to_remove = [x[0] for x in relatedness[:algorithm_data['removed_count']]]
    
    # Create a "ruined" solution shell
    new_routes = []
    for r in current_sol.routes:
        new_routes.append([t for t in r if t not in tasks_to_remove])
        
    new_task_tugboats = {t: tugs[:] for t, tugs in current_sol.task_tugboats.items() if t not in tasks_to_remove}
    new_task_start_times = {t: time for t, time in current_sol.task_start_times.items() if t not in tasks_to_remove}
    
    # 3. RECREATE PHASE: Best-Fit Insertion
    # Tasks to try and (re)insert: removed tasks + tasks never assigned
    all_unassigned = [i for i in range(1, num_tasks + 1) if i not in new_task_tugboats]
    random.shuffle(all_unassigned) # Add stochasticity to recreation
    
    best_op = None
    best_insertion_cost = float('inf')

    for task_id in all_unassigned:
        # Check requirements
        min_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        tw_low = problem_state['task_time_window_lower'][task_id-1]
        tw_high = problem_state['task_time_window_upper'][task_id-1]
        duration = problem_state['task_service_time'][task_id-1]
        
        # Candidate tugboats (must have enough total HP)
        # For simplicity in this heuristic, we look for the single best tugboat or a pair
        for k in range(num_tugboats):
            if problem_state['tugboat_horsepower'][k] < min_hp and max_tugs == 1:
                continue
                
            route = new_routes[k]
            base_idx = problem_state['tugboat_base_assignment'][k]
            
            # Try every insertion position
            for pos in range(len(route) + 1):
                # Calculate arrival time
                if pos == 0:
                    prev_node = base_idx
                    ready_time = 0
                else:
                    prev_node = route[pos-1]
                    ready_time = new_task_start_times[prev_node] + problem_state['task_service_time'][prev_node-1]
                
                travel_key = f"{prev_node}_{task_id}"
                arr_time = ready_time + time_matrix.get(travel_key, 999)
                start_time = max(arr_time, tw_low)
                
                # Feasibility checks
                if start_time > tw_high: continue
                
                # Check next node in route
                if pos < len(route):
                    next_node = route[pos]
                    travel_to_next = time_matrix.get(f"{task_id}_{next_node}", 999)
                    if start_time + duration + travel_to_next > new_task_start_times[next_node]:
                        continue
                else:
                    # Check return to base
                    dest_node = num_tasks - base_idx
                    travel_to_base = time_matrix.get(f"{task_id}_{dest_node}", 999)
                    if start_time + duration + travel_to_base > problem_state['planning_horizon']:
                        continue
                
                # Calculate local fuel cost (simplified)
                cost = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * time_matrix.get(travel_key, 0)
                
                if cost < best_insertion_cost:
                    best_insertion_cost = cost
                    # Create the operator (using the predefined InsertTaskOperator)
                    best_op = InsertTaskOperator(tugboat_ids=k, task_id=task_id, positions=pos, start_time=start_time)

    # If no improvement found, return a dummy or None (Hyper-heuristic will handle)
    if best_op:
        return best_op, algorithm_data
    else:
        # If we can't re-insert, return something to potentially change search space
        algorithm_data['removed_count'] = random.randint(1, max(1, num_tasks // 4))
        return None, algorithm_data
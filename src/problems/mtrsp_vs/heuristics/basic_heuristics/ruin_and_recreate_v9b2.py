import random
import math

def ruin_and_recreate_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate (LNS) strategy.
    Ruin: Removes a seed task and its most geographically/temporally related neighbors.
    Recreate: Attempts to re-insert unassigned tasks using a fuel-efficient insertion logic.
    """
    
    # 1. Initialization and Data Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    # Track unassigned tasks
    all_tasks = set(range(1, num_tasks + 1))
    unassigned = list(all_tasks - set(solved_tasks))
    
    # 2. RUIN PHASE: Remove tasks if solution is not empty
    # If there are solved tasks, we remove a "neighborhood" of tasks
    if solved_tasks and len(solved_tasks) > 1:
        # Parameter: Ruin size (between 10% and 30% of solved tasks)
        ruin_size = max(1, int(len(solved_tasks) * random.uniform(0.1, 0.3)))
        
        # Select a seed task to remove
        seed = random.choice(solved_tasks)
        to_remove = [seed]
        
        # Find neighbors based on geographic distance (exit of i to entrance of j)
        neighbors = []
        for t in solved_tasks:
            if t == seed: continue
            d = dist_matrix.get(f'{seed}_{t}', 100.0)
            neighbors.append((t, d))
        
        neighbors.sort(key=lambda x: x[1])
        to_remove.extend([n[0] for n in neighbors[:ruin_size-1]])
        
        # Execute Ruin by creating a new solution structure without these tasks
        # In this hyper-heuristic framework, we return an operator. 
        # Since we must return a SINGLE operator, and Append/Insert are constructive,
        # we focus the 'Recreate' logic on one unassigned task to provide an incremental step.
        unassigned.extend(to_remove)
        random.shuffle(unassigned)

    # 3. RECREATE PHASE: Select an unassigned task and find the best insertion
    if not unassigned:
        return None, algorithm_data

    target_task = unassigned[0]
    idx = target_task - 1
    
    # Task requirements
    req_hp = problem_state['task_min_horsepower'][idx]
    max_tugs = problem_state['task_max_tugs'][idx]
    tw_a = problem_state['task_time_window_lower'][idx]
    tw_b = problem_state['task_time_window_upper'][idx]
    d_s = problem_state['task_service_distance'][idx]
    
    best_op = None
    min_added_fuel = float('inf')
    
    # Try all speed levels (0: slow, 1: med, 2: fast)
    for speed_lvl in [0, 1, 2]:
        v_s = problem_state['speed_values'][speed_lvl]
        service_time = d_s / v_s
        
        # Try finding a single tugboat that satisfies HP (Cheapest insertion)
        for k in range(problem_state['num_tugboats']):
            if problem_state['tugboat_horsepower'][k] >= req_hp:
                route = current_sol.routes[k]
                # Try all insertion positions
                for pos in range(len(route) + 1):
                    # Simple feasibility check for time
                    # Prev node exit time
                    if pos == 0:
                        prev_node = 0
                        ready_time = 0
                    else:
                        prev_task = route[pos-1]
                        prev_node = prev_task
                        # Approximate finish time of previous task
                        ready_time = current_sol.task_start_times[prev_task] + \
                                     (problem_state['task_service_distance'][prev_task-1] / 
                                      problem_state['speed_values'][current_sol.task_service_speeds[prev_task]])
                    
                    dist_to = dist_matrix.get(f'{prev_node}_{target_task}', 0 if prev_node == -1 else 50.0)
                    arrival_time = ready_time + (dist_to / 10.0) # Assume medium transit
                    
                    start_time = max(tw_a, arrival_time)
                    
                    if start_time <= tw_b and (start_time + service_time) <= problem_state['planning_horizon']:
                        # Calculate fuel proxy: alpha * HP * dist_service * speed_factor
                        fuel_cost = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * \
                                    d_s * problem_state['speed_power_coefficients'][speed_lvl]
                        
                        if fuel_cost < min_added_fuel:
                            min_added_fuel = fuel_cost
                            from InsertTaskOperator import InsertTaskOperator
                            best_op = InsertTaskOperator(
                                tugboat_ids=[k],
                                task_id=target_task,
                                positions=[pos],
                                start_time=float(start_time),
                                service_speed=speed_lvl,
                                transit_speeds_to=[1], # Medium
                                transit_speeds_from=[1]
                            )

    # 4. Return the best reconstruction operator found
    return best_op, algorithm_data
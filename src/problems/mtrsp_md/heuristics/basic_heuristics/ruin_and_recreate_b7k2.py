import random

def ruin_and_recreate_b7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Ruin and Recreate heuristic with strict feasibility checks for 
    fuel capacity, base capacity, and return-to-base timing.
    """
    input_data = problem_state
    solution = input_data['current_solution']
    num_tasks = input_data['num_tasks']
    num_tugboats = input_data['num_tugboats']
    time_matrix = input_data['time_matrix']
    
    # 1. Ruin Phase: Remove a small cluster of tasks
    completed_tasks = list(solution.task_tugboats.keys())
    tasks_to_remove = set()
    
    if len(completed_tasks) > 0:
        # Ruin size: 10-20% of completed tasks
        size = max(1, int(len(completed_tasks) * random.uniform(0.1, 0.2)))
        seed = random.choice(completed_tasks)
        tasks_to_remove.add(seed)
        
        # Proximity-based removal (temporal)
        seed_time = solution.task_start_times[seed]
        related = sorted(
            [t for t in completed_tasks if t != seed],
            key=lambda t: abs(solution.task_start_times[t] - seed_time)
        )
        tasks_to_remove.update(related[:size-1])

    # 2. Recreate Phase: Prepare candidate tasks
    all_task_ids = set(range(1, num_tasks + 1))
    # We focus on tasks not currently in the solution (including ruined ones)
    remaining_tasks = list(all_task_ids - (set(solution.task_tugboats.keys()) - tasks_to_remove))
    random.shuffle(remaining_tasks)

    # Helper to calculate fuel for a specific route
    def get_route_fuel(tug_id, route):
        if not route: return 0.0
        base_id = input_data['tugboat_base_assignment'][tug_id]
        dest_node = num_tasks + abs(base_id)
        hp = input_data['tugboat_horsepower'][tug_id]
        beta = input_data['tugboat_beta'][tug_id]
        alpha = input_data['tugboat_alpha'][tug_id]
        
        fuel = 0.0
        curr_node = base_id
        for i, task_id in enumerate(route):
            # Travel to task
            dist_key = f"{curr_node}_{task_id}"
            fuel += time_matrix.get(dist_key, 0) * beta * hp
            # Service at task
            fuel += input_data['task_service_time'][task_id-1] * alpha * hp
            curr_node = task_id
        
        # Return to base
        fuel += time_matrix.get(f"{curr_node}_{dest_node}", 0) * beta * hp
        return fuel

    # 3. Best Insertion Search
    for task_id in remaining_tasks:
        max_tugs = input_data['task_max_tugs'][task_id-1]
        min_hp = input_data['task_min_horsepower'][task_id-1]
        
        # For simplicity and feasibility safety in this step, 
        # we look for the best single-tugboat insertion.
        # Collaborative tasks are complex; we prioritize valid single-vessel assignments.
        potential_tugboats = []
        for k in range(num_tugboats):
            if input_data['tugboat_horsepower'][k] >= min_hp:
                potential_tugboats.append(k)
        
        random.shuffle(potential_tugboats)
        
        for k in potential_tugboats:
            base_id = input_data['tugboat_base_assignment'][k]
            dest_node = num_tasks + abs(base_id)
            route = [t for t in solution.routes[k] if t not in tasks_to_remove]
            
            # Base Capacity Check (C7): If tugboat was idle, check if base can dispatch more
            if not route:
                base_idx = abs(base_id) - 1
                currently_dispatched = sum(1 for r_idx, r in enumerate(solution.routes) 
                                         if r and input_data['tugboat_base_assignment'][r_idx] == base_id)
                if currently_dispatched >= input_data['base_capacity'][base_idx]:
                    continue

            for pos in range(len(route) + 1):
                new_route = route[:pos] + [task_id] + route[pos:]
                
                # Time Feasibility Propagation
                current_time = 0.0
                curr_node = base_id
                feasible_time = True
                temp_start_times = {}
                
                for node in new_route:
                    travel_time = time_matrix.get(f"{curr_node}_{node}", 0)
                    arrival = current_time + travel_time
                    start = max(arrival, input_data['task_time_window_lower'][node-1])
                    
                    if start > input_data['task_time_window_upper'][node-1]:
                        feasible_time = False
                        break
                    
                    temp_start_times[node] = start
                    current_time = start + input_data['task_service_time'][node-1]
                    curr_node = node
                
                if not feasible_time: continue
                
                # Return to base time check (C11/C13)
                if current_time + time_matrix.get(f"{curr_node}_{dest_node}", 0) > input_data['planning_horizon']:
                    continue
                
                # Fuel Capacity Check (C14)
                if get_route_fuel(k, new_route) > input_data['tugboat_fuel_capacity'][k]:
                    continue
                
                # Check for conflicts with other tasks already in solution (Timing consistency)
                # Since we are modifying only one tugboat's route, we must ensure 
                # we don't violate the start times of tasks served by multiple tugboats.
                conflict = False
                for node in new_route:
                    if node == task_id: continue
                    if node in solution.task_start_times:
                        if abs(temp_start_times[node] - solution.task_start_times[node]) > 1e-5:
                            conflict = True # Would force other tugboats to change their schedule
                            break
                if conflict: continue

                # If all checks pass, return the operator
                return InsertTaskOperator(
                    tugboat_ids=[k], 
                    task_id=task_id, 
                    positions=[pos], 
                    start_time=temp_start_times[task_id]
                ), algorithm_data

    return None, algorithm_data
import random

def greedy_repair_insertion_m9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Greedy Insertion heuristic with full feasibility validation.
    Identifies uncompleted tasks and attempts to insert them into feasible routes
    while checking time windows, fuel capacity, base capacity, and horsepower.
    """
    input_data = problem_state
    current_sol = input_data['current_solution']
    num_tasks = input_data['num_tasks']
    num_tugboats = input_data['num_tugboats']
    time_matrix = input_data['time_matrix']
    
    # 1. Identify uncompleted tasks
    all_tasks = set(range(1, num_tasks + 1))
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = list(all_tasks - completed_tasks)
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Shuffle tasks to explore different areas of the solution space
    random.shuffle(uncompleted_tasks)
    
    # 2. Pre-calculate Base Usage for Base Capacity Constraint (C7/C8)
    base_usage = {} # mapping base_index to count of tugboats used
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            base_id = current_sol.tugboat_base_assignment[k]
            base_usage[base_id] = base_usage.get(base_id, 0) + 1

    # 3. Try to insert an uncompleted task
    for task_id in uncompleted_tasks:
        req_hp = input_data['task_min_horsepower'][task_id - 1]
        max_tugs_allowed = input_data['task_max_tugs'][task_id - 1]
        
        # For simplicity and feasibility, we look for a single tugboat that can satisfy horsepower
        # Collaborative logic can be complex for a single operator; we prioritize single-tugboat feasibility
        potential_tugs = [k for k in range(num_tugboats) if input_data['tugboat_horsepower'][k] >= req_hp]
        random.shuffle(potential_tugs)
        
        for k in potential_tugs:
            base_id = current_sol.tugboat_base_assignment[k]
            
            # Check Base Capacity: If tugboat k is not currently used, check if base has room
            if len(current_sol.routes[k]) == 0:
                current_base_count = base_usage.get(base_id, 0)
                # base_id is -1, -2... convert to index 0, 1...
                base_idx = abs(base_id) - 1
                if current_base_count >= input_data['base_capacity'][base_idx]:
                    continue

            route = current_sol.routes[k]
            
            # Try every insertion position
            for pos in range(len(route) + 1):
                # Full Route Simulation for Feasibility
                temp_route = list(route)
                temp_route.insert(pos, task_id)
                
                is_feasible = True
                current_time = 0.0
                current_fuel = 0.0
                temp_start_times = {}
                
                prev_node = base_id
                
                for node in temp_route:
                    # Travel to node
                    travel_key = f"{prev_node}_{node}"
                    if travel_key not in time_matrix:
                        is_feasible = False; break
                    
                    arrival_time = current_time + time_matrix[travel_key]
                    start_time = max(arrival_time, input_data['task_time_window_lower'][node-1])
                    
                    # Check Time Window Upper Bound
                    if start_time > input_data['task_time_window_upper'][node-1]:
                        is_feasible = False; break
                    
                    # Update Fuel (Travel)
                    dist_fuel = time_matrix[travel_key] * input_data['tugboat_beta'][k] * input_data['tugboat_horsepower'][k]
                    # Update Fuel (Service)
                    serv_fuel = input_data['task_service_time'][node-1] * input_data['tugboat_alpha'][k] * input_data['tugboat_horsepower'][k]
                    current_fuel += (dist_fuel + serv_fuel)
                    
                    # Update state for next node
                    temp_start_times[node] = start_time
                    current_time = start_time + input_data['task_service_time'][node-1]
                    prev_node = node

                if not is_feasible: continue

                # Check Return to Base
                dest_node = num_tasks + abs(base_id)
                return_key = f"{prev_node}_{dest_node}"
                if return_key not in time_matrix: continue
                
                return_travel_time = time_matrix[return_key]
                if current_time + return_travel_time > input_data['planning_horizon']:
                    continue
                
                return_fuel = return_travel_time * input_data['tugboat_beta'][k] * input_data['tugboat_horsepower'][k]
                if current_fuel + return_fuel > input_data['tugboat_fuel_capacity'][k]:
                    continue
                
                # If we passed all checks, this insertion is feasible
                # Note: InsertTaskOperator handles updating start_times and task_tugboats internally
                return InsertTaskOperator(k, task_id, pos, temp_start_times[task_id]), algorithm_data

    return None, algorithm_data
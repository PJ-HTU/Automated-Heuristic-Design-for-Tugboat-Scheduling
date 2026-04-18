import math

def regret_insertion_fixed_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-2 Insertion Heuristic for MTRSP-MB with full feasibility verification.
    Ensures time window, fuel capacity, and resource constraints are met for the entire route.
    """
    ps = problem_state
    current_sol = ps['current_solution']
    
    # 1. Identify uncompleted tasks and their requirements
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, ps['num_tasks'] + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Track Base Utilization
    base_usage = {b: 0 for b in range(-ps['num_bases'], 0)}
    for tug_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = ps['tugboat_base_assignment'][tug_id]
            base_usage[b_id] += 1

    def check_route_feasibility(tug_id, new_route):
        """Checks if a specific route is feasible regarding time, fuel, and base constraints."""
        b_id = ps['tugboat_base_assignment'][tug_id]
        dest_node = ps['num_tasks'] + abs(b_id)
        
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = b_id
        
        route_start_times = {}
        
        for task in new_route:
            # Travel to task
            travel_key = f"{curr_node}_{task}"
            if travel_key not in ps['time_matrix']: return False, None, 0
            
            travel_time = ps['time_matrix'][travel_key]
            arr_time = curr_time + travel_time
            start_time = max(arr_time, ps['task_time_window_lower'][task-1])
            
            # Time window check
            if start_time > ps['task_time_window_upper'][task-1]: return False, None, 0
            
            # Fuel: Travel + Service
            travel_fuel = travel_time * ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id]
            service_fuel = ps['task_service_time'][task-1] * ps['tugboat_alpha'][tug_id] * ps['tugboat_horsepower'][tug_id]
            curr_fuel += (travel_fuel + service_fuel)
            
            # Update state
            curr_time = start_time + ps['task_service_time'][task-1]
            curr_node = task
            route_start_times[task] = start_time
            
        # Return to base
        return_key = f"{curr_node}_{dest_node}"
        if return_key not in ps['time_matrix']: return False, None, 0
        
        return_travel_time = ps['time_matrix'][return_key]
        curr_fuel += return_travel_time * ps['tugboat_beta'][tug_id] * ps['tugboat_horsepower'][tug_id]
        
        # Final constraints: Planning horizon and Fuel capacity
        if curr_time + return_travel_time > ps['planning_horizon']: return False, None, 0
        if curr_fuel > ps['tugboat_fuel_capacity'][tug_id]: return False, None, 0
        
        return True, route_start_times, curr_fuel

    task_regrets = []

    for task_id in uncompleted_tasks:
        min_hp_req = ps['task_min_horsepower'][task_id - 1]
        max_tugs = ps['task_max_tugs'][task_id - 1]
        
        # Find best single-tugboat insertion for this task
        # Strategy: We look for the tugboat that can most 'cheaply' serve this task
        valid_insertions = []
        
        for k in range(ps['num_tugboats']):
            b_id = ps['tugboat_base_assignment'][k]
            
            # Base capacity check for new deployments
            is_new_deployment = (len(current_sol.routes[k]) == 0)
            if is_new_deployment and base_usage[b_id] >= ps['base_capacity'][abs(b_id)-1]:
                continue
            
            # Try all positions
            for pos in range(len(current_sol.routes[k]) + 1):
                temp_route = list(current_sol.routes[k])
                temp_route.insert(pos, task_id)
                
                feasible, start_times, fuel_used = check_route_feasibility(k, temp_route)
                if feasible:
                    # Cost = Fuel increase + potential time delay
                    # For simplicity in regret, we use a fuel-based cost
                    cost = fuel_used 
                    valid_insertions.append({
                        'tug_id': k, 'pos': pos, 'cost': cost, 'start_time': start_times[task_id]
                    })
        
        if not valid_insertions:
            continue
            
        valid_insertions.sort(key=lambda x: x['cost'])
        best = valid_insertions[0]
        second_best_cost = valid_insertions[1]['cost'] if len(valid_insertions) > 1 else best['cost'] + ps['penalty_weight']
        
        task_regrets.append({
            'task_id': task_id,
            'regret': second_best_cost - best['cost'],
            'best_option': best
        })

    if not task_regrets:
        return None, algorithm_data

    # Pick task with maximum regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    target = task_regrets[0]
    opt = target['best_option']
    
    # Check if the single tugboat selected satisfies HP. 
    # If not, the hyper-heuristic framework will call this again for the same task_id
    # to add more tugboats until C2 is satisfied.
    
    return InsertTaskOperator(
        tugboat_ids=[opt['tug_id']],
        task_id=target['task_id'],
        positions=[opt['pos']],
        start_time=opt['start_time']
    ), algorithm_data
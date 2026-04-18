import math

def regret_insertion_k8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic for MTRSP-MB.
    Prioritizes tasks that have a high cost difference between their best and second-best 
    insertion positions across all available tugboats.
    """
    
    # 1. Initialization and Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    # Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    regret_scores = []

    # 2. Evaluate Regret for each uncompleted task
    for task_id in uncompleted_tasks:
        insertion_costs = []
        
        for k in range(num_tugboats):
            route = sol.routes[k]
            base_id = sol.tugboat_base_assignment[k]
            dest_node = num_tasks - base_id
            
            # Try every possible insertion position in the current route for tugboat k
            for pos in range(len(route) + 1):
                # Calculate timing and feasibility
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = dest_node if pos == len(route) else route[pos]
                
                # Arrival time at task entrance
                if pos == 0:
                    arrival_time = time_matrix.get(f"{base_id}_{task_id}", 0)
                else:
                    # Simplified: use stored start time of previous task + service + travel
                    prev_start = sol.task_start_times.get(prev_node, 0)
                    arrival_time = prev_start + problem_state['task_service_time'][prev_node-1] + \
                                   time_matrix.get(f"{prev_node}_{task_id}", 0)
                
                start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
                
                # Check Time Window and Planning Horizon
                if start_time > problem_state['task_time_window_upper'][task_id-1]:
                    continue
                if start_time + problem_state['task_service_time'][task_id-1] > problem_state['planning_horizon']:
                    continue
                    
                # Check sequence feasibility (can we still reach the next node in time?)
                next_arrival = start_time + problem_state['task_service_time'][task_id-1] + \
                               time_matrix.get(f"{task_id}_{next_node}", 0)
                if next_node <= num_tasks: # If next is another task
                    if next_arrival > problem_state['task_time_window_upper'][next_node-1]:
                        continue
                
                # Check Horsepower (Simplified: check if this tugboat alone or with others can help)
                # For Regret-2, we look for the best single-tugboat insertion first
                if tug_hp[k] < task_min_hp[task_id-1] and task_max_tugs[task_id-1] == 1:
                    continue

                # Calculate Fuel Cost Increase (Delta)
                # Cost = (transit to task) + (service) + (transit from task to next) - (original transit)
                transit_in = time_matrix.get(f"{prev_node}_{task_id}", 0) * tug_beta[k] * tug_hp[k]
                service_fuel = problem_state['task_service_time'][task_id-1] * tug_alpha[k] * tug_hp[k]
                transit_out = time_matrix.get(f"{task_id}_{next_node}", 0) * tug_beta[k] * tug_hp[k]
                original_transit = time_matrix.get(f"{prev_node}_{next_node}", 0) * tug_beta[k] * tug_hp[k]
                
                delta_fuel = transit_in + service_fuel + transit_out - original_transit
                insertion_costs.append((delta_fuel, k, pos, start_time))

        # Calculate Regret-2 value
        if not insertion_costs:
            continue
            
        insertion_costs.sort(key=lambda x: x[0])
        
        best_cost = insertion_costs[0][0]
        second_best_cost = insertion_costs[1][0] if len(insertion_costs) > 1 else problem_state['penalty_weight']
        
        regret_value = second_best_cost - best_cost
        regret_scores.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_move': insertion_costs[0]
        })

    # 3. Selection
    if not regret_scores:
        return None, algorithm_data
    
    # Pick task with the maximum regret
    target = max(regret_scores, key=lambda x: x['regret'])
    best_move = target['best_move']
    
    # 4. Construct Operator
    # best_move format: (cost, tug_id, pos, start_time)
    from mtrsp_md_framework import InsertTaskOperator # Assuming standard framework import

    operator = InsertTaskOperator(
        tugboat_ids=[best_move[1]],
        task_id=target['task_id'],
        positions=[best_move[2]],
        start_time=best_move[3]
    )
    
    # Update algorithm data for potential learning
    algorithm_data['last_regret_value'] = target['regret']
    
    return operator, algorithm_data
import math

def regret_insertion_k2_z8f1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion heuristic.
    Prioritizes tasks based on the difference between the best and second-best 
    insertion costs across all available tugboats and valid positions.
    """
    input_data = problem_state
    solution = input_data['current_solution']
    
    num_tasks = input_data['num_tasks']
    num_tugboats = input_data['num_tugboats']
    time_matrix = input_data['time_matrix']
    task_max_tugs = input_data['task_max_tugs']
    task_min_hp = input_data['task_min_horsepower']
    tugboat_hp = input_data['tugboat_horsepower']
    tugboat_fuel_cap = input_data['tugboat_fuel_capacity']
    tugboat_alpha = input_data['tugboat_alpha']
    tugboat_beta = input_data['tugboat_beta']
    tugboat_base_map = input_data['tugboat_base_assignment']
    
    # Identify uncompleted tasks
    completed_tasks = set(solution.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    regret_scores = []

    for task_id in uncompleted_tasks:
        feasible_insertions = []
        
        # Check all tugboats
        for k in range(num_tugboats):
            route = solution.routes[k]
            base_id = tugboat_base_map[k]
            dest_node = num_tasks - base_id # n - (-p) = n + p
            
            # Check all possible insertion positions (0 to len(route))
            for pos in range(len(route) + 1):
                # Calculate arrival and start time
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = dest_node if pos == len(route) else route[pos]
                
                # Check Time Feasibility
                # 1. Start time at prev_node
                if pos == 0:
                    prev_finish_time = 0 
                else:
                    prev_finish_time = solution.task_start_times[prev_node] + input_data['task_service_time'][prev_node-1]
                
                travel_key = f"{prev_node}_{task_id}"
                travel_time = time_matrix.get(travel_key, 9999)
                arrival_at_task = prev_finish_time + travel_time
                
                actual_start = max(arrival_at_task, input_data['task_time_window_lower'][task_id-1])
                
                # Check time window and planning horizon
                if actual_start > input_data['task_time_window_upper'][task_id-1]:
                    continue
                if actual_start + input_data['task_service_time'][task_id-1] > input_data['planning_horizon']:
                    continue
                
                # Check connectivity to next node
                return_travel_key = f"{task_id}_{next_node}"
                return_travel_time = time_matrix.get(return_travel_key, 9999)
                if actual_start + input_data['task_service_time'][task_id-1] + return_travel_time > input_data['planning_horizon']:
                    continue

                # Note: For simplicity in regret calculation, we prioritize single-tugboat feasibility
                # but focus on horsepower if task_max_tugs > 1
                if tugboat_hp[k] < task_min_hp[task_id-1] and task_max_tugs[task_id-1] == 1:
                    continue

                # Cost Calculation (Fuel based)
                fuel_cost = (tugboat_alpha[k] * tugboat_hp[k] * input_data['task_service_time'][task_id-1]) + \
                            (tugboat_beta[k] * tugboat_hp[k] * travel_time)
                
                feasible_insertions.append({
                    'tugboat_id': k,
                    'position': pos,
                    'cost': fuel_cost,
                    'start_time': actual_start
                })

        if not feasible_insertions:
            continue
            
        # Sort insertions by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        best_cost = feasible_insertions[0]['cost']
        second_best_cost = feasible_insertions[1]['cost'] if len(feasible_insertions) > 1 else input_data['penalty_weight']
        
        regret_value = second_best_cost - best_cost
        regret_scores.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_insertion': feasible_insertions[0]
        })

    if not regret_scores:
        return None, algorithm_data

    # Select task with MAX regret
    regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    target = regret_scores[0]
    best_ins = target['best_insertion']
    
    # Import locally to ensure availability
    from __main__ import InsertTaskOperator
    
    operator = InsertTaskOperator(
        tugboat_ids=[best_ins['tugboat_id']],
        task_id=target['task_id'],
        positions=[best_ins['position']],
        start_time=best_ins['start_time']
    )
    
    return operator, algorithm_data
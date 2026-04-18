import math

def regret_two_insertion_k8v2(problem_state, algorithm_data, **kwargs):
    """
    Implements a Regret-2 Insertion heuristic for MTRSP-MB.
    Focuses on the difference between the best and second-best insertion costs 
    to prioritize tasks that are 'at risk' of losing their optimal assignment.
    """
    # 1. Initialization and Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_beta = problem_state['tugboat_beta']
    tug_alpha = problem_state['tugboat_alpha']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    regret_scores = []

    # 2. Evaluate insertion options for each uncompleted task
    for task_id in uncompleted_tasks:
        insertion_options = []
        
        # We simplify by looking for the best single tugboat or minimum necessary coalition
        # For Regret-2, we need at least two feasible 'options' (tugboat groups)
        for k in range(num_tugboats):
            # Check basic feasibility: Horsepower of single tugboat
            # (In this heuristic, we prioritize single-tugboat matches or simple pairs for speed)
            if tug_hp[k] < task_min_hp[task_id-1]:
                continue
                
            base_id = tug_base_map[k]
            route = current_sol.routes[k]
            
            # Try every insertion position in the existing route
            for pos in range(len(route) + 1):
                # Calculate node sequence
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = (num_tasks - base_id) if pos == len(route) else route[pos]
                
                # Check Time Constraints
                # Simple check: travel from prev to task, and task to next
                travel_in = time_matrix.get(f"{prev_node}_{task_id}", 9999)
                travel_out = time_matrix.get(f"{task_id}_{next_node}", 9999)
                
                # Estimated arrival time (very rough heuristic estimation)
                # In a real scenario, we'd propagate times, here we use a lower-bound estimate
                arrival_time = travel_in # Placeholder for actual accumulated time
                if arrival_time > problem_state['task_time_window_upper'][task_id-1]:
                    continue
                
                # Calculate Fuel Cost Delta
                # Fuel = distance * beta * HP
                added_fuel = (travel_in + travel_out) * tug_beta[k] * tug_hp[k]
                added_fuel += problem_state['task_service_time'][task_id-1] * tug_alpha[k] * tug_hp[k]
                
                insertion_options.append({
                    'tug_id': k,
                    'pos': pos,
                    'cost': added_fuel,
                    'start_time': max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
                })
        
        # Sort options by cost
        insertion_options.sort(key=lambda x: x['cost'])
        
        if len(insertion_options) >= 2:
            regret = insertion_options[1]['cost'] - insertion_options[0]['cost']
            regret_scores.append((regret, task_id, insertion_options[0]))
        elif len(insertion_options) == 1:
            # High regret if only one option exists
            regret_scores.append((problem_state['penalty_weight'], task_id, insertion_options[0]))

    # 3. Select task with maximum regret
    if not regret_scores:
        return None, algorithm_data
        
    regret_scores.sort(key=lambda x: x[0], reverse=True)
    best_regret_task = regret_scores[0]
    
    _, task_to_insert, best_opt = best_regret_task
    
    # 4. Generate Operator
    # We use InsertTaskOperator as it's more flexible than Append
    operator = InsertTaskOperator(
        tugboat_ids=[best_opt['tug_id']],
        task_id=task_to_insert,
        positions=[best_opt['pos']],
        start_time=best_opt['start_time']
    )
    
    return operator, algorithm_data
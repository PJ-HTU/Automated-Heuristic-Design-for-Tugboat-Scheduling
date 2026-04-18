def regret_insertion_k9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic.
    Calculates the 'regret' value (difference between best and second-best insertion cost)
    for all uncompleted tasks and inserts the task with the highest regret.
    """
    import math

    # 1. Identify uncompleted tasks
    completed_tasks = set(problem_state['current_solution'].task_tugboats.keys())
    all_tasks = set(range(1, problem_state['num_tasks'] + 1))
    uncompleted_tasks = list(all_tasks - completed_tasks)

    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Extract problem parameters
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    routes = problem_state['current_solution'].routes
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']

    def calculate_insertion_cost(task_id, tug_id, pos):
        """Calculates feasibility and cost (travel time) for inserting a task."""
        route = routes[tug_id]
        base_id = tug_base[tug_id]
        
        # Determine predecessor and successor nodes
        prev_node = base_id if pos == 0 else route[pos-1]
        if pos == len(route):
            next_node = problem_state['num_tasks'] - base_id # Destination node
        else:
            next_node = route[pos]

        # Check temporal feasibility
        # Approximate arrival time based on previous task in route
        if pos == 0:
            arrival_time = time_matrix.get(f"{base_id}_{task_id}", 999)
        else:
            prev_start = problem_state['current_solution'].task_start_times.get(prev_node, 0)
            arrival_time = prev_start + task_dur[prev_node-1] + time_matrix.get(f"{prev_node}_{task_id}", 999)
        
        start_time = max(arrival_time, task_tw_lower[task_id-1])
        
        # Basic Feasibility Check
        if start_time > task_tw_upper[task_id-1]:
            return float('inf'), None
        
        # Check return to base feasibility (Time)
        return_time = start_time + task_dur[task_id-1] + time_matrix.get(f"{task_id}_{next_node}", 999)
        if return_time > problem_state['planning_horizon']:
            return float('inf'), None
            
        # Cost is defined as the increase in transit time
        added_transit = time_matrix.get(f"{prev_node}_{task_id}", 999) + \
                        time_matrix.get(f"{task_id}_{next_node}", 999) - \
                        time_matrix.get(f"{prev_node}_{next_node}", 999)
        
        return added_transit, start_time

    # 3. Compute Regret for each task
    task_insertion_options = []

    for task_id in uncompleted_tasks:
        feasible_insertions = []
        
        # Check every tugboat and every position
        for tug_id in range(num_tugs):
            for pos in range(len(routes[tug_id]) + 1):
                cost, s_time = calculate_insertion_cost(task_id, tug_id, pos)
                if cost != float('inf'):
                    feasible_insertions.append({
                        'tug_id': tug_id,
                        'pos': pos,
                        'cost': cost,
                        'start_time': s_time
                    })
        
        if not feasible_insertions:
            continue

        # Sort insertions by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        # Calculate Regret-2 (Step between 1st and 2nd best)
        best_cost = feasible_insertions[0]['cost']
        second_best_cost = feasible_insertions[1]['cost'] if len(feasible_insertions) > 1 else best_cost + 1000
        regret_value = second_best_cost - best_cost
        
        task_insertion_options.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_insertion': feasible_insertions[0]
        })

    if not task_insertion_options:
        return None, algorithm_data

    # 4. Select task with maximum regret (The most "urgent" task)
    task_insertion_options.sort(key=lambda x: x['regret'], reverse=True)
    best_option = task_insertion_options[0]
    
    # 5. Handle collaborative requirements (Check if single tug is enough)
    target_task = best_option['task_id']
    best_ins = best_option['best_insertion']
    
    if tug_hp[best_ins['tug_id']] >= task_min_hp[target_task-1]:
        # Single tug is sufficient
        from mtrsp_md_framework import InsertTaskOperator
        operator = InsertTaskOperator(
            tugboat_ids=[best_ins['tug_id']],
            task_id=target_task,
            positions=[best_ins['pos']],
            start_time=best_ins['start_time']
        )
        return operator, algorithm_data
    else:
        # Collaborative logic: In this heuristic version, if regret-based best tug 
        # isn't enough, we try to pair it with the next best available tug for that task
        # specific to the insertion context.
        return None, algorithm_data
import math

def regret_k_insertion_a8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-K Insertion heuristic. 
    Focuses on the 'regret' cost - the difference between the best and second-best insertion options.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_assignments = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    k_regret = kwargs.get('k_regret', 2)
    task_insertion_candidates = []

    for task_id in uncompleted_tasks:
        valid_insertions = []
        
        # Try every tugboat for this task (simplified to single-tugboat insertion for regret logic)
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            home_base = base_assignments[k]
            dest_node = num_tasks - home_base
            
            # Check if tugboat alone can satisfy horsepower (simplified heuristic selection)
            if tug_hp[k] < task_min_hp[task_id - 1]:
                continue
                
            # Try every insertion position
            for pos in range(len(route) + 1):
                # Calculate timing and feasibility
                prev_node = home_base if pos == 0 else route[pos-1]
                next_node = dest_node if pos == len(route) else route[pos]
                
                # Check travel time connectivity
                t_prev_to_task = time_matrix.get(f"{prev_node}_{task_id}", 9999)
                t_task_to_next = time_matrix.get(f"{task_id}_{next_node}", 9999)
                
                # Simple feasibility check (Time Windows)
                arrival_time = 0 # In a real scenario, we'd track cumulative time
                if pos > 0:
                    # Estimate based on current solution start times
                    arrival_time = current_sol.task_start_times[prev_node] + service_time[prev_node-1] + t_prev_to_task
                else:
                    arrival_time = t_prev_to_task
                
                if arrival_time <= tw_upper[task_id-1]:
                    start_time = max(arrival_time, tw_lower[task_id-1])
                    
                    # Marginal cost calculation (Transit fuel)
                    # Cost = Fuel(prev->task) + Fuel(task->next) - Fuel(prev->next)
                    t_direct = time_matrix.get(f"{prev_node}_{next_node}", 9999)
                    added_time = (t_prev_to_task + t_task_to_next) - t_direct
                    marginal_fuel = added_time * beta[k] * tug_hp[k] + (service_time[task_id-1] * alpha[k] * tug_hp[k])
                    
                    valid_insertions.append({
                        'tugboat_id': k,
                        'position': pos,
                        'cost': marginal_fuel,
                        'start_time': start_time
                    })
        
        if valid_insertions:
            valid_insertions.sort(key=lambda x: x['cost'])
            
            # Calculate Regret Value: sum of differences between top k and the best
            regret_value = 0
            if len(valid_insertions) > 1:
                # Use up to k_regret best costs
                best_cost = valid_insertions[0]['cost']
                for i in range(1, min(len(valid_insertions), k_regret)):
                    regret_value += (valid_insertions[i]['cost'] - best_cost)
            else:
                # If only one possible insertion, give it a high priority (pseudo-regret)
                regret_value = 5000 
            
            task_insertion_candidates.append({
                'task_id': task_id,
                'regret': regret_value,
                'best_option': valid_insertions[0]
            })

    if not task_insertion_candidates:
        return None, algorithm_data

    # 3. Select task with maximum regret
    task_insertion_candidates.sort(key=lambda x: x['regret'], reverse=True)
    winner = task_insertion_candidates[0]
    best_opt = winner['best_option']
    
    # 4. Generate Operator
    from mtrsp_md_framework import InsertTaskOperator
    
    operator = InsertTaskOperator(
        tugboat_ids=[best_opt['tugboat_id']],
        task_id=winner['task_id'],
        positions=[best_opt['position']],
        start_time=best_opt['start_time']
    )
    
    return operator, algorithm_data
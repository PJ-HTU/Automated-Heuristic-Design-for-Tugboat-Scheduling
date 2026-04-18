import math

def regret_insertion_k8v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic.
    Focuses on the opportunity cost of not scheduling a task in its primary best position.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Helper to calculate insertion cost (Fuel-based)
    def calculate_insertion_cost(task_id, tug_id, pos, sol):
        route = sol.routes[tug_id]
        base_id = tg_base_map[tug_id]
        
        # Determine nodes
        prev_node = base_id if pos == 0 else route[pos-1]
        next_node = (num_tasks - base_id) if pos == len(route) else route[pos]
        
        # Keys for time matrix
        k1 = f"{prev_node}_{task_id}"
        k2 = f"{task_id}_{next_node}"
        k_orig = f"{prev_node}_{next_node}"
        
        if k1 not in time_matrix or k2 not in time_matrix:
            return float('inf'), None
            
        t_in = time_matrix[k1]
        t_out = time_matrix[k2]
        t_saved = time_matrix.get(k_orig, 0)
        
        # Delta fuel (Transit)
        added_transit = (t_in + t_out - t_saved) * problem_state['tugboat_beta'][tug_id] * tg_hp[tug_id]
        # Service fuel
        service_fuel = task_dur[task_id-1] * problem_state['tugboat_alpha'][tug_id] * tg_hp[tug_id]
        
        cost = added_transit + service_fuel
        
        # Temporal Check (Simplified for the heuristic)
        # Calculate arrival time
        if pos == 0:
            arrival = t_in
        else:
            prev_start = sol.task_start_times.get(prev_node, 0)
            arrival = prev_start + task_dur[prev_node-1] + t_in
            
        start_time = max(arrival, tw_lower[task_id-1])
        
        if start_time > tw_upper[task_id-1]:
            return float('inf'), None
            
        return cost, start_time

    # 4. For each uncompleted task, find top 2 cheapest insertions
    task_regrets = []
    
    for task_id in uncompleted_tasks:
        feasible_insertions = []
        # Check every tugboat and position
        for k in range(num_tugboats):
            # Basic constraint: Single tugboat must meet HP if possible, 
            # or we look for the best single-tug contribution
            for p in range(len(current_sol.routes[k]) + 1):
                cost, s_time = calculate_insertion_cost(task_id, k, p, current_sol)
                if cost != float('inf'):
                    feasible_insertions.append({
                        'tug_id': k, 'pos': p, 'cost': cost, 'time': s_time
                    })
        
        if not feasible_insertions:
            continue
            
        # Sort by cost
        feasible_insertions.sort(key=lambda x: x['cost'])
        
        best = feasible_insertions[0]
        # Regret is difference to 2nd best, or a large value if only one option exists
        regret_value = (feasible_insertions[1]['cost'] - best['cost']) if len(feasible_insertions) > 1 else 1e6
        
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_config': best
        })

    if not task_regrets:
        return None, algorithm_data

    # 5. Select task with maximum regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    target = task_regrets[0]
    best_cfg = target['best_config']
    
    # Check if a single tugboat satisfies HP; if not, this simple version skips 
    # (Advanced regret would handle coalitions, but here we prioritize route logic)
    if tg_hp[best_cfg['tug_id']] < task_min_hp[target['task_id']-1]:
        # Try to find a partner (very basic logic to preserve diversity)
        return None, algorithm_data

    # 6. Return Operator
    from mtrsp_md_framework import InsertTaskOperator
    
    op = InsertTaskOperator(
        tugboat_ids=[best_cfg['tug_id']],
        task_id=target['task_id'],
        positions=[best_cfg['pos']],
        start_time=best_cfg['time']
    )
    
    return op, algorithm_data
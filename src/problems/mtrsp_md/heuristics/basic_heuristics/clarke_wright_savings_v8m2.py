import math

def clarke_wright_savings_v8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings-based heuristic for MTRSP-MB.
    Focuses on merging task sequences based on travel time savings.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_assign = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unscheduled Tasks
    scheduled_tasks = set(current_sol.task_tugboats.keys())
    unscheduled_tasks = [i for i in range(1, num_tasks + 1) if i not in scheduled_tasks]
    
    if not unscheduled_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix (Multi-Base aware)
    # Savings S_ij = Cost(Base->i->Base) + Cost(Base->j->Base) - Cost(Base->i->j->Base)
    savings = []
    for i_idx, i in enumerate(unscheduled_tasks):
        for j_idx, j in enumerate(unscheduled_tasks):
            if i == j: continue
            
            # For each base, calculate potential savings
            for b_idx in range(1, num_bases + 1):
                base_node = -b_idx
                dest_node = num_tasks + b_idx
                
                # Retrieve travel times from matrix
                key_bi = f"{base_node}_{i}"
                key_ij = f"{i}_{j}"
                key_jb = f"{j}_{dest_node}"
                key_ib = f"{i}_{dest_node}"
                key_bj = f"{base_node}_{j}"
                
                if all(k in time_matrix for k in [key_bi, key_ij, key_jb, key_ib, key_bj]):
                    s_val = time_matrix[key_ib] + time_matrix[key_bj] - time_matrix[key_ij]
                    if s_val > 0:
                        savings.append({
                            'i': i, 'j': j, 's': s_val, 'base': base_node
                        })
    
    # Sort savings in descending order
    savings.sort(key=lambda x: x['s'], reverse=True)

    # 4. Attempt to apply the best feasible saving (Merge or New Route)
    for save in savings:
        task_i, task_j, base_idx = save['i'], save['j'], save['base']
        
        # Find tugboats at this base
        available_tugs = [k for k, b in enumerate(tug_base_assign) if b == base_idx]
        
        # Check if base capacity allows more departures (if creating new routes)
        # Simplified: Check if we can find enough HP to serve the sequence i -> j
        for tug_id in available_tugs:
            # Check if tug is idle (not in any route)
            if len(current_sol.routes[tug_id]) == 0:
                # Calculate timing for sequence: Base -> i -> j -> Base
                # Arrival at i
                arr_i = time_matrix[f"{base_idx}_{task_i}"]
                start_i = max(arr_i, task_tw_lower[task_i-1])
                
                # Feasibility i
                if start_i > task_tw_upper[task_i-1]: continue
                
                # Arrival at j
                arr_j = start_i + task_service_time[task_i-1] + time_matrix[f"{task_i}_{task_j}"]
                start_j = max(arr_j, task_tw_lower[task_j-1])
                
                # Feasibility j
                if start_j > task_tw_upper[task_j-1]: continue
                
                # HP check (simplified for single tug first)
                if tug_hp[tug_id] >= task_min_hp[task_i-1] and tug_hp[tug_id] >= task_min_hp[task_j-1]:
                    # Check Fuel
                    # Fuel = (transit_dist * beta * hp) + (service_dur * alpha * hp)
                    # We skip detailed fuel check here for brevity, relying on the validator later
                    
                    # Create the operator: Append i then Append j
                    # In a hyper-heuristic, we return one operator. We'll return an insertion for task_i.
                    # The next iteration of the heuristic will naturally pick up task_j if it's still best.
                    return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_i, start_time=start_i), algorithm_data

    # 5. Fallback: Simple base-to-task assignment if no savings are productive
    for task_id in unscheduled_tasks:
        for b_idx in range(1, num_bases + 1):
            base_node = -b_idx
            available_tugs = [k for k, b in enumerate(tug_base_assign) if b == base_node]
            for t_id in available_tugs:
                if len(current_sol.routes[t_id]) == 0 and tug_hp[t_id] >= task_min_hp[task_id-1]:
                    start_time = max(time_matrix[f"{base_node}_{task_id}"], task_tw_lower[task_id-1])
                    if start_time <= task_tw_upper[task_id-1]:
                        return AppendTaskOperator(tugboat_ids=t_id, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
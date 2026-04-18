import math

def clarke_wright_savings_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings-based heuristic adapted for Multi-Base constraints.
    Focuses on route merging efficiency to minimize transit fuel and maximize task completion.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # S(i, j) = d(base, i) + d(j, base) - d(i, j)
    # Since we have multiple bases, we evaluate savings relative to each base
    savings = []
    for b_idx in range(1, num_bases + 1):
        base_origin = -b_idx
        base_dest = num_tasks + b_idx
        
        for i in unserved_tasks:
            for j in unserved_tasks:
                if i == j: continue
                
                key_bi = f"{base_origin}_{i}"
                key_jb = f"{j}_{base_dest}"
                key_ij = f"{i}_{j}"
                
                if key_bi in time_matrix and key_jb in time_matrix and key_ij in time_matrix:
                    # Metric: Time saved by linking i -> j instead of two separate trips from/to base
                    s_val = time_matrix[key_bi] + time_matrix[key_jb] - time_matrix[key_ij]
                    if s_val > 0:
                        savings.append({
                            's': s_val,
                            'i': i,
                            'j': j,
                            'base': base_origin
                        })

    # Sort savings in descending order
    savings.sort(key=lambda x: x['s'], reverse=True)

    # 4. Attempt to apply the best feasible savings merge or a single task insertion
    for move in savings:
        target_task = move['i']
        base_node = move['base']
        
        # Find available tugboats from this specific base
        available_tugs = [
            k for k, b in enumerate(tug_base_map) 
            if b == base_node and not current_sol.routes[k]
        ]
        
        if not available_tugs:
            continue
            
        # Check if task i can be served (HP requirement)
        required_hp = task_min_hp[target_task - 1]
        selected_tugs = []
        accumulated_hp = 0
        
        for k in available_tugs:
            selected_tugs.append(k)
            accumulated_hp += tug_hp[k]
            if accumulated_hp >= required_hp and len(selected_tugs) <= task_max_tugs[target_task - 1]:
                break
        
        if accumulated_hp >= required_hp:
            # Calculate earliest possible start time
            max_travel_time = 0
            for k in selected_tugs:
                travel_key = f"{base_node}_{target_task}"
                max_travel_time = max(max_travel_time, time_matrix.get(travel_key, 0))
            
            start_time = max(max_travel_time, problem_state['task_time_window_lower'][target_task - 1])
            
            # Verify time window
            if start_time <= problem_state['task_time_window_upper'][target_task - 1]:
                from collections import namedtuple
                # Using AppendTaskOperator as the primary constructive tool
                # In a Savings context, we start the route with the first task of the best pair
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=target_task, start_time=start_time), algorithm_data

    # 5. Fallback: If no high-savings pair is feasible, try to pick the most isolated unserved task
    # (Diversity: Ruin and Recreate logic often benefits from filling gaps)
    for task_id in unserved_tasks:
        required_hp = task_min_hp[task_id - 1]
        for b_idx in range(1, num_bases + 1):
            base_node = -b_idx
            available_tugs = [k for k, b in enumerate(tug_base_map) if b == base_node and not current_sol.routes[k]]
            
            selected_tugs = []
            accumulated_hp = 0
            for k in available_tugs:
                selected_tugs.append(k)
                accumulated_hp += tug_hp[k]
                if accumulated_hp >= required_hp: break
                
            if accumulated_hp >= required_hp and len(selected_tugs) <= task_max_tugs[task_id - 1]:
                travel_key = f"{base_node}_{task_id}"
                start_time = max(time_matrix.get(travel_key, 0), problem_state['task_time_window_lower'][task_id - 1])
                if start_time <= problem_state['task_time_window_upper'][task_id - 1]:
                    return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
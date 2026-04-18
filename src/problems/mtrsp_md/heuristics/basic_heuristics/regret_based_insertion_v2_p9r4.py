import math

def regret_based_insertion_v2_p9r4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a 2-Regret Insertion heuristic for the MTRSP-MB.
    Prioritizes tasks where the difference between the best and second-best 
    insertion cost is largest, specifically accounting for collaborative tugboat requirements.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    sol = problem_state['current_solution']
    
    # Identify uncompleted tasks (1-based indexing for tasks)
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    regret_list = []

    for task_id in uncompleted_tasks:
        insertion_options = []
        
        # We look for feasible insertion points at the end of routes (Append)
        # To simplify the combinatorial tugboat selection, we rank tugboats by proximity/availability
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Evaluate each tugboat for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            route = sol.routes[k]
            last_node = route[-1] if route else sol.tugboat_base_assignment[k]
            
            # Calculate arrival time at task entrance
            travel_key = f"{last_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 9999)
            
            # Earliest start time based on previous task completion
            if not route:
                ready_time = 0
            else:
                ready_time = sol.task_start_times[last_node] + service_times[last_node-1]
            
            arrival_time = ready_time + travel_time
            start_time = max(arrival_time, tw_lower[t_idx])
            
            # Feasibility Check: Time Window and Fuel (simplified fuel check)
            if start_time <= tw_upper[t_idx]:
                # Cost is estimated as travel time + service fuel proxy
                cost = travel_time * tug_hp[k] 
                tugboat_candidates.append((k, start_time, cost))
        
        # Sort tugboats by cost for this task
        tugboat_candidates.sort(key=lambda x: x[2])
        
        # Try to form the best and second-best groups (Greedy groups for Regret)
        # Grouping logic: Pick top tugboats until HP requirement is met
        def find_best_group(candidates):
            current_hp = 0
            selected_tugs = []
            max_start = 0
            total_group_cost = 0
            for k, start, cost in candidates:
                selected_tugs.append(k)
                current_hp += tug_hp[k]
                max_start = max(max_start, start)
                total_group_cost += cost
                if current_hp >= required_hp:
                    if len(selected_tugs) <= max_tugs:
                        return total_group_cost, selected_tugs, max_start
                    break
            return None, None, None

        # Best Group
        cost1, tugs1, start1 = find_best_group(tugboat_candidates)
        
        if cost1 is not None:
            # Second Best Group (skip the very best tugboat to find alternative)
            cost2, tugs2, start2 = find_best_group(tugboat_candidates[1:])
            
            if cost2 is None:
                cost2 = cost1 + 5000 # High penalty if no second option exists
            
            regret_value = cost2 - cost1
            insertion_options.append({
                'task_id': task_id,
                'regret': regret_value,
                'tugs': tugs1,
                'start_time': start1
            })

    if not insertion_options:
        return None, algorithm_data

    # 2. Selection: Pick the task with the LARGEST regret
    best_insertion = max(insertion_options, key=lambda x: x['regret'])
    
    # 3. Create Operator
    from mtrsp_md_problem import AppendTaskOperator
    operator = AppendTaskOperator(
        tugboat_ids=best_insertion['tugs'],
        task_id=best_insertion['task_id'],
        start_time=best_insertion['start_time']
    )
    
    return operator, algorithm_data
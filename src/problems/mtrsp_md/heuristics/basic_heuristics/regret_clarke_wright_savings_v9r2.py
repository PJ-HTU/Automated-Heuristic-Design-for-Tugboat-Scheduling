def regret_clarke_wright_savings_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-based Clarke-Wright Savings heuristic.
    Strategies used: Clarke-Wright Savings logic, Look-ahead Regret calculation.
    """
    import math

    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unassigned Tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 3. Calculate Regret and Savings for each unassigned task
    # We look for the best tugboat to append this task to
    candidate_insertions = []
    
    for task_id in unassigned_tasks:
        tugboat_scores = []
        
        for k in range(num_tugboats):
            base_idx = tug_base_map[k]
            route = current_sol.routes[k]
            
            # Determine last node and current time
            if not route:
                last_node = base_idx
                curr_time = 0.0
            else:
                last_node = route[-1]
                curr_time = current_sol.task_start_times[last_node] + task_durations[last_node-1]
            
            # Distance from last node to new task
            travel_key = f"{last_node}_{task_id}"
            if travel_key not in time_matrix:
                continue
                
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_l[task_id-1])
            
            # Feasibility Check (Time Window & Horsepower solo potential)
            if start_time <= task_tw_u[task_id-1]:
                # Savings logic: dist(Base, Task) - dist(Last, Task)
                # High savings means the task is geographically 'on the way'
                base_to_task_key = f"{base_idx}_{task_id}"
                base_dist = time_matrix.get(base_to_task_key, 999.0)
                savings = base_dist - travel_time
                
                # Penalty for being late in the window to preserve flexibility
                time_penalty = (start_time - task_tw_l[task_id-1]) * 0.1
                score = savings - time_penalty
                
                tugboat_scores.append({
                    'tugboat_id': k,
                    'score': score,
                    'start_time': start_time
                })
        
        if tugboat_scores:
            # Sort by score descending
            tugboat_scores.sort(key=lambda x: x['score'], reverse=True)
            
            # Calculate 2-step Regret: Score(Best) - Score(Second Best)
            best = tugboat_scores[0]
            regret = best['score'] - (tugboat_scores[1]['score'] if len(tugboat_scores) > 1 else -1000.0)
            
            candidate_insertions.append({
                'task_id': task_id,
                'tugboat_id': best['tugboat_id'],
                'start_time': best['start_time'],
                'regret': regret,
                'score': best['score']
            })

    if not candidate_insertions:
        return None, algorithm_data

    # 4. Selection: Pick the task with the highest Regret
    # High regret means if we don't pick this tugboat-task pair now, 
    # the alternative is much worse.
    candidate_insertions.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = candidate_insertions[0]
    
    # 5. Handle Collaborative Requirement
    # Check if solo horsepower is enough
    target_task = best_candidate['task_id']
    req_hp = task_min_hp[target_task-1]
    assigned_tug_hp = tug_hp[best_candidate['tugboat_id']]
    
    if assigned_tug_hp >= req_hp:
        # Single tugboat is sufficient
        op = AppendTaskOperator(
            tugboat_ids=best_candidate['tugboat_id'],
            task_id=target_task,
            start_time=best_candidate['start_time']
        )
    else:
        # Need collaborative coalition (Simplified coalition: find the best partner)
        coalition = [best_candidate['tugboat_id']]
        current_hp = assigned_tug_hp
        
        # Look for the next best tugboat for this specific task
        potential_partners = []
        for k in range(num_tugboats):
            if k == best_candidate['tugboat_id']: continue
            # Basic geographic check for partner
            base_to_task_key = f"{tug_base_map[k]}_{target_task}"
            if base_to_task_key in time_matrix:
                potential_partners.append((k, tug_hp[k]))
        
        # Sort partners by HP descending to fill requirement quickly
        potential_partners.sort(key=lambda x: x[1], reverse=True)
        
        for p_id, p_hp in potential_partners:
            if current_hp < req_hp:
                coalition.append(p_id)
                current_hp += p_hp
            else:
                break
        
        op = AppendTaskOperator(
            tugboat_ids=coalition,
            task_id=target_task,
            start_time=best_candidate['start_time']
        )

    return op, algorithm_data
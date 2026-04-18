import math

def clarke_wright_savings_decomposition_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings algorithm adapted for the Multi-Base Tugboat problem.
    Focuses on base-specific decomposition and route merging based on spatio-temporal savings.
    """
    # 1. Initialization and Data Extraction
    num_tasks = problem_state['num_tasks']
    num_bases = problem_state['num_bases']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Decomposition: Group tugboats by base
    base_to_tugs = {}
    for t_id, b_id in enumerate(tug_base_map):
        if b_id not in base_to_tugs:
            base_to_tugs[b_id] = []
        base_to_tugs[b_id].append(t_id)

    # 3. Calculate Savings Matrix
    # Savings S_ij = Cost(Base, i) + Cost(i, Base) + Cost(Base, j) + Cost(j, Base) 
    #                - [Cost(Base, i) + Cost(i, j) + Cost(j, Base)]
    # Simplified: S_ij = Cost(i, Base) + Cost(Base, j) - Cost(i, j)
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            
            # Check if tasks are temporally compatible (rough check)
            # Finish i + travel i->j <= Latest start of j
            if f"{i}_{j}" not in time_matrix: continue
            
            # We calculate base-independent spatial savings first
            # Use average base distance for the savings estimate
            avg_return_i = sum(time_matrix.get(f"{i}_{num_tasks + abs(b)}", 0) for b in range(-1, -num_bases-1, -1)) / num_bases
            avg_out_j = sum(time_matrix.get(f"{abs(b)}_{j}", 0) for b in range(-1, -num_bases-1, -1)) / num_bases
            
            s_val = avg_return_i + avg_out_j - time_matrix[f"{i}_{j}"]
            if s_val > 0:
                savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Selection: Pick a high-saving pair and try to assign to a base
    for _, task_i, task_j in savings:
        # Try to find a base that can handle both tasks
        for b_id, tugs in base_to_tugs.items():
            # Filter tugs that are currently idle (empty routes)
            idle_tugs = [t for t in tugs if not current_sol.routes[t]]
            if not idle_tugs: continue
            
            # Check if this base's tugboats can satisfy task requirements
            # For simplicity, we try to assign the pair to the most powerful idle tugboat
            idle_tugs.sort(key=lambda x: tug_hp[x], reverse=True)
            candidate_tug = idle_tugs[0]
            
            # Feasibility Check: HP Requirement
            if tug_hp[candidate_tug] < task_min_hp[task_i-1] or tug_hp[candidate_tug] < task_min_hp[task_j-1]:
                continue
                
            # Feasibility Check: Time Windows
            t_start_i = max(problem_state['task_time_window_lower'][task_i-1], time_matrix.get(f"{b_id}_{task_i}", 0))
            if t_start_i > problem_state['task_time_window_upper'][task_i-1]: continue
            
            t_arrival_j = t_start_i + problem_state['task_service_time'][task_i-1] + time_matrix[f"{task_i}_{task_j}"]
            t_start_j = max(problem_state['task_time_window_lower'][task_j-1], t_arrival_j)
            
            if t_start_j <= problem_state['task_time_window_upper'][task_j-1]:
                # We found a valid merge! 
                # Since we need to return an Operator, and our Solution structure builds routes 
                # incrementally or via insertion, we use AppendTaskOperator for the first task.
                # The next iteration of the meta-heuristic will likely pick up task_j.
                
                # Update algorithm_data to "remember" we want to pair task_j next
                algorithm_data['savings_chain'] = (candidate_tug, task_j, t_start_j)
                
                from typing import List, Union
                return AppendTaskOperator(tugboat_ids=candidate_tug, task_id=task_i, start_time=t_start_i), algorithm_data

    # 5. Fallback: If no savings-based merge is found, try assigning the hardest task to its nearest base
    uncompleted_tasks.sort(key=lambda x: task_min_hp[x-1], reverse=True)
    target_task = uncompleted_tasks[0]
    
    for b_id, tugs in base_to_tugs.items():
        idle_tugs = [t for t in tugs if not current_sol.routes[t]]
        if not idle_tugs: continue
        
        # Check if collective horsepower is possible from this base
        total_hp = sum(tug_hp[t] for t in idle_tugs)
        if total_hp >= task_min_hp[target_task-1]:
            # Use required number of tugboats
            selected_tugs = []
            current_hp = 0
            for t in sorted(idle_tugs, key=lambda x: tug_hp[x], reverse=True):
                selected_tugs.append(t)
                current_hp += tug_hp[t]
                if current_hp >= task_min_hp[target_task-1] or len(selected_tugs) >= problem_state['task_max_tugs'][target_task-1]:
                    break
            
            t_start = max(problem_state['task_time_window_lower'][target_task-1], 
                         time_matrix.get(f"{b_id}_{target_task}", 0))
            
            if t_start <= problem_state['task_time_window_upper'][target_task-1]:
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=target_task, start_time=t_start), algorithm_data

    return None, algorithm_data
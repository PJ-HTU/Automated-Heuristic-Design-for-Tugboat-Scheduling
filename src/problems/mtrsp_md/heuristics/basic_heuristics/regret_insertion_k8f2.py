import math

def regret_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic for MTRSP-MB.
    Focuses on tasks with the highest 'regret' value (difference between best and second-best insertion cost).
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    t_lower = problem_state['task_time_window_lower']
    t_upper = problem_state['task_time_window_upper']
    t_service = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    sol = problem_state['current_solution']
    
    # Identify uncompleted tasks (1-indexed)
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Candidate Evaluation for each uncompleted task
    regret_scores = [] # List of (regret_value, task_id, best_op)
    
    for task_id in uncompleted_tasks:
        insertion_options = [] # List of (cost, operator)
        
        # Try every tugboat as a potential lead (or single) server
        for k in range(num_tugboats):
            route = sol.routes[k]
            base_id = tug_base[k]
            
            # Try all insertion positions in the current route
            for pos in range(len(route) + 1):
                # Calculate arrival time and feasibility
                # Determine prev_node and next_node
                if pos == 0:
                    prev_node = str(base_id)
                    prev_time = 0
                else:
                    prev_node = str(route[pos-1])
                    prev_time = sol.task_start_times[route[pos-1]] + t_service[route[pos-1]-1]
                
                travel_key = f"{prev_node}_{task_id}"
                travel_time = time_matrix.get(travel_key, 9999)
                arrival_time = prev_time + travel_time
                start_time = max(arrival_time, t_lower[task_id-1])
                
                # Basic Time Window and HP check
                if start_time > t_upper[task_id-1]:
                    continue
                
                # Check collaborative needs
                assigned_tugs = [k]
                current_hp = tug_hp[k]
                
                # If HP insufficient, greedily look for the nearest idle tugboat to help
                if current_hp < task_min_hp[task_id-1]:
                    other_tugs = sorted(
                        [ot for ot in range(num_tugboats) if ot != k],
                        key=lambda x: abs(tug_hp[x] - (task_min_hp[task_id-1] - current_hp))
                    )
                    for ot in other_tugs:
                        if len(assigned_tugs) >= task_max_tugs[task_id-1]: break
                        # Simplified helper feasibility: check if ot can reach task_id by start_time
                        # (In a full regret, we would check ot's route positions, but we simplify for performance)
                        if len(sol.routes[ot]) == 0: # Only use idle tugs as helpers for simplicity in heuristic
                            current_hp += tug_hp[ot]
                            assigned_tugs.append(ot)
                        if current_hp >= task_min_hp[task_id-1]: break
                
                if current_hp < task_min_hp[task_id-1]:
                    continue
                
                # Calculate cost (Travel time increase + distance to next node)
                if pos < len(route):
                    next_node = str(route[pos])
                    added_travel = time_matrix.get(f"{task_id}_{next_node}", 9999)
                    cost = travel_time + added_travel - time_matrix.get(f"{prev_node}_{next_node}", 0)
                else:
                    dest_node = str(num_tasks - base_id)
                    cost = travel_time + time_matrix.get(f"{task_id}_{dest_node}", 0)
                
                # Create operator
                if len(assigned_tugs) == 1:
                    op = InsertTaskOperator(k, task_id, pos, start_time)
                else:
                    # Multi-tug insertion: lead tug at pos, helpers at end of their (empty) routes
                    t_ids = assigned_tugs
                    positions = [pos] + [0] * (len(assigned_tugs)-1)
                    op = InsertTaskOperator(t_ids, task_id, positions, start_time)
                
                insertion_options.append((cost, op))
        
        # 3. Calculate Regret-2
        if not insertion_options:
            continue
        
        insertion_options.sort(key=lambda x: x[0])
        best_cost = insertion_options[0][0]
        second_best_cost = insertion_options[1][0] if len(insertion_options) > 1 else 10000.0 # High penalty
        
        regret_value = second_best_cost - best_cost
        regret_scores.append((regret_value, task_id, insertion_options[0][1]))

    # 4. Return the operator for the task with the highest regret
    if not regret_scores:
        return None, algorithm_data
    
    regret_scores.sort(key=lambda x: x[0], reverse=True)
    best_op = regret_scores[0][2]
    
    return best_op, algorithm_data
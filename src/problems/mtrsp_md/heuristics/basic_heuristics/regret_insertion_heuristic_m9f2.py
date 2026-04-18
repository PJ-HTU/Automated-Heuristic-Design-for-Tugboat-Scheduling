import math

def regret_insertion_heuristic_m9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion heuristic.
    Identifies the task with the largest difference between its best and second-best 
    insertion costs across all available tugboat routes and bases.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Pre-calculate current end-of-route info for each tugboat
    # Tugboat state: (current_node, current_time, current_fuel)
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = current_sol.tugboat_base_assignment[k]
        
        if not route:
            curr_node = home_base
            curr_time = 0.0
        else:
            curr_node = route[-1]
            curr_time = current_sol.task_start_times[curr_node] + serv_time[curr_node-1]
        
        tugboat_states.append({
            'node': curr_node,
            'time': curr_time,
            'base': home_base
        })

    regret_scores = []

    # 3. For each uncompleted task, find the best and second-best insertion (append) costs
    for task_id in uncompleted_tasks:
        insertion_costs = []
        
        # We need to find a coalition of tugboats that satisfy HP and MaxTugs
        # For this heuristic, we simplify by looking at individual tugboat suitability
        for k in range(num_tugboats):
            k_state = tugboat_states[k]
            hp_k = problem_state['tugboat_horsepower'][k]
            
            # Check reachability from current node to task
            travel_key = f"{k_state['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = k_state['time'] + time_matrix[travel_key]
            start_time = max(arrival_time, tw_lower[task_id-1])
            
            # Time Window and Planning Horizon check
            if start_time > tw_upper[task_id-1] or (start_time + serv_time[task_id-1]) > problem_state['planning_horizon']:
                continue
            
            # Distance to return to home base (feasibility check)
            return_key = f"{task_id}_{num_tasks + abs(k_state['base'])}"
            if return_key not in time_matrix: continue

            # Cost = Travel time (proxy for fuel/efficiency) 
            # We prioritize earlier starts to keep the schedule tight
            cost = start_time 
            insertion_costs.append((cost, k, start_time))

        insertion_costs.sort(key=lambda x: x[0])
        
        if len(insertion_costs) == 0:
            continue
        elif len(insertion_costs) == 1:
            # High regret if only one tugboat can serve it
            regret_val = problem_state['big_M'] 
            regret_scores.append((regret_val, task_id, [insertion_costs[0]]))
        else:
            # Regret-2: Difference between 2nd best and 1st best
            regret_val = insertion_costs[1][0] - insertion_costs[0][0]
            regret_scores.append((regret_val, task_id, [insertion_costs[0]]))

    if not regret_scores:
        return None, algorithm_data

    # 4. Pick task with the highest regret
    regret_scores.sort(key=lambda x: x[0], reverse=True)
    best_regret = regret_scores[0]
    target_task = best_regret[1]
    best_insertion = best_regret[2][0] # (cost, tug_id, start_time)
    
    tug_id = best_insertion[1]
    scheduled_start = best_insertion[2]

    # 5. Check if task needs more than one tugboat (HP requirement)
    hp_provided = problem_state['tugboat_horsepower'][tug_id]
    required_hp = task_min_hp[target_task-1]
    assigned_tugs = [tug_id]
    
    if hp_provided < required_hp:
        # Try to find the closest supporting tugboats that can arrive by scheduled_start
        for k in range(num_tugboats):
            if k == tug_id: continue
            if len(assigned_tugs) >= task_max_tugs[target_task-1]: break
            
            k_state = tugboat_states[k]
            travel_key = f"{k_state['node']}_{target_task}"
            if travel_key in time_matrix:
                if k_state['time'] + time_matrix[travel_key] <= scheduled_start:
                    assigned_tugs.append(k)
                    hp_provided += problem_state['tugboat_horsepower'][k]
            
            if hp_provided >= required_hp: break

    # Final check: does the coalition meet the HP requirement?
    if hp_provided < required_hp:
        # If we can't fulfill HP, skip this task for now (don't return an operator)
        return None, algorithm_data

    # 6. Generate the operator
    from mtrsp_md_solution import AppendTaskOperator
    operator = AppendTaskOperator(
        tugboat_ids=assigned_tugs,
        task_id=target_task,
        start_time=scheduled_start
    )

    return operator, algorithm_data
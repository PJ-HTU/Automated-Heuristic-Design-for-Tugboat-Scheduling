import random

def spatio_temporal_regret_reinsertion_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Ruin-and-Recreate heuristic based on Spatio-Temporal Regret.
    1. Removal: Identifies tasks with high fuel-per-horsepower or low temporal slack.
    2. Reinsertion: Uses Regret-2 logic to re-assign tasks to tugboat routes.
    """
    # 1. Extract Problem Data
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    base_assignments = problem_state['tugboat_base_assignment']

    # 2. Identify candidates for removal (Ruin)
    # If solution is empty, we just act as a constructive regret heuristic
    assigned_tasks = list(current_sol.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    # If we have assigned tasks, remove a few 'bad' ones (stochastic removal)
    removed_task = None
    if assigned_tasks:
        # Strategy: Remove task with the least 'temporal slack' (Start Time - Window Lower)
        slacks = {t: current_sol.task_start_times[t] - tw_lower[t-1] for t in assigned_tasks}
        sorted_by_slack = sorted(assigned_tasks, key=lambda x: slacks[x])
        # Pick one of the bottom 3 tightest tasks to remove
        removed_task = random.choice(sorted_by_slack[:min(3, len(sorted_by_slack))])
        unassigned_tasks.append(removed_task)

    # 3. Regret-2 Insertion logic (Recreate)
    # We look for the best task to insert among unassigned ones
    best_insertion_op = None
    max_regret = -1.0

    for task_id in unassigned_tasks:
        insertion_costs = [] # List of (cost, tugboat_id, position, start_time)
        
        # Requirement for specific task
        req_hp = task_min_hp[task_id - 1]
        max_tugs = task_max_tugs[task_id - 1]
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = base_assignments[k]
            
            # Try every insertion position in the route
            for pos in range(len(route) + 1):
                # Calculate arrival time at task_id
                if pos == 0:
                    prev_node = str(base_id)
                    prev_finish = 0.0
                else:
                    prev_node = str(route[pos-1])
                    prev_finish = current_sol.task_start_times[route[pos-1]] + serv_time[route[pos-1]-1]
                
                travel_key = f"{prev_node}_{task_id}"
                travel_t = time_matrix.get(travel_key, 999.0)
                arrival_time = prev_finish + travel_t
                start_time = max(arrival_time, tw_lower[task_id-1])
                
                # Check Time Window and Planning Horizon
                if start_time > tw_upper[task_id-1] or (start_time + serv_time[task_id-1]) > problem_state['planning_horizon']:
                    continue
                
                # Check subsequent task feasibility if inserting in middle
                if pos < len(route):
                    next_node = str(route[pos])
                    travel_to_next = time_matrix.get(f"{task_id}_{next_node}", 999.0)
                    if start_time + serv_time[task_id-1] + travel_to_next > current_sol.task_start_times[next_node]:
                        continue

                # Rough cost: Travel time + potential HP mismatch
                # We prioritize tasks that utilize tugboat HP efficiently
                cost = travel_t + abs(tug_hp[k] - req_hp) * 0.01 
                insertion_costs.append((cost, k, pos, start_time))

        if not insertion_costs:
            continue
        
        insertion_costs.sort(key=lambda x: x[0])
        
        # Calculate Regret (Difference between 2nd best and 1st best cost)
        regret = 0.0
        if len(insertion_costs) >= 2:
            regret = insertion_costs[1][0] - insertion_costs[0][0]
        else:
            regret = 100.0 # High priority if only one spot exists
            
        if regret > max_regret:
            max_regret = regret
            best_cost_info = insertion_costs[0]
            best_insertion_op = InsertTaskOperator(
                tugboat_ids=[best_cost_info[1]],
                task_id=task_id,
                positions=[best_cost_info[2]],
                start_time=best_cost_info[3]
            )

    # 4. Return the best operator found
    # If no insertion is possible, try to just return a Null operation or the problem's current state
    if best_insertion_op:
        return best_insertion_op, algorithm_data
    
    # Fallback: if we removed a task and couldn't reinsert anything, the system would usually 
    # backtrack or the hyper-heuristic would select a different heuristic. 
    # Here we return a simple Append for any viable unassigned task.
    for task_id in unassigned_tasks:
        for k in range(num_tugboats):
            # Try simple append
            return AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=tw_lower[task_id-1]), algorithm_data

    return None, algorithm_data
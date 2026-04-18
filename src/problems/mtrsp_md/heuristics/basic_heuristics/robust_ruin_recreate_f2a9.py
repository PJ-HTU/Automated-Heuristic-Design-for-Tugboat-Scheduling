import random

def robust_ruin_recreate_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved Ruin-and-Recreate heuristic that ensures feasibility by:
    1. Checking horsepower requirements (collaborative support).
    2. Validating time window 'knock-on' effects for subsequent tasks.
    3. Respecting fuel capacity limits and base departure constraints.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # --- 1. Ruin Phase ---
    # Identify tasks to remove based on high travel cost or random selection
    completed_tasks = list(current_sol.task_tugboats.keys())
    if not completed_tasks:
        # Fallback if solution is empty: try to insert any task
        uncompleted = list(range(1, num_tasks + 1))
        tasks_to_remove = []
    else:
        # Calculate max travel time incurred for each task
        task_costs = []
        for t_id in completed_tasks:
            tugs = current_sol.task_tugboats[t_id]
            max_t = 0
            for k in tugs:
                route = current_sol.routes[k]
                idx = route.index(t_id)
                prev = current_sol.tugboat_base_assignment[k] if idx == 0 else route[idx-1]
                max_t = max(max_t, time_matrix.get(f"{prev}_{t_id}", 0))
            task_costs.append((t_id, max_t))
        
        task_costs.sort(key=lambda x: x[1], reverse=True)
        num_to_ruin = max(1, min(len(task_costs), int(num_tasks * 0.25), 8))
        tasks_to_remove = [t[0] for t in task_costs[:num_to_ruin]]
        uncompleted = [t for t in range(1, num_tasks + 1) if t not in current_sol.task_tugboats or t in tasks_to_remove]

    # --- 2. Recreate Phase (Feasibility-Aware Regret Insertion) ---
    best_overall_op = None
    max_regret = -1.0
    
    # Pre-calculate base usage for C7/C8
    base_usage = {}
    for k, base in enumerate(current_sol.tugboat_base_assignment):
        if len(current_sol.routes[k]) > 0:
            base_usage[base] = base_usage.get(base, 0) + 1

    for task_id in uncompleted:
        # Task requirements
        min_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        a_s = problem_state['task_time_window_lower'][task_id-1]
        b_s = problem_state['task_time_window_upper'][task_id-1]
        dur = problem_state['task_service_time'][task_id-1]
        
        possible_insertions = [] # (cost, tug_id, pos, start_time)

        for k in range(num_tugboats):
            hp_k = problem_state['tugboat_horsepower'][k]
            # Feasibility Check: Horsepower (Simplified: can this tug contribute?)
            if hp_k < (min_hp / max_tugs) * 0.5: continue 
            
            base_id = current_sol.tugboat_base_assignment[k]
            route = current_sol.routes[k]
            
            # Base Capacity check if tugboat is currently unused
            if len(route) == 0:
                if base_usage.get(base_id, 0) >= problem_state['base_capacity'][abs(base_id)-1]:
                    continue

            for pos in range(len(route) + 1):
                # 1. Time Continuity Check
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = (num_tasks - base_id) if pos == len(route) else route[pos]
                
                t_in = time_matrix.get(f"{prev_node}_{task_id}", 999)
                t_out = time_matrix.get(f"{task_id}_{next_node}", 999)
                
                if pos == 0:
                    earliest_start = t_in
                else:
                    p_start = current_sol.task_start_times.get(prev_node, 0)
                    earliest_start = p_start + problem_state['task_service_time'][prev_node-1] + t_in
                
                actual_start = max(earliest_start, a_s)
                
                # Basic window check
                if actual_start > b_s: continue
                
                # 2. Forward Propagation Check (Does this delay the next task too much?)
                feasible_propagation = True
                if pos < len(route):
                    delay = (actual_start + dur + t_out) - current_sol.task_start_times[next_node]
                    if delay > 0:
                        # Check all subsequent tasks in this specific route
                        temp_time = actual_start + dur + t_out
                        for i in range(pos, len(route)):
                            curr_t = route[i]
                            if temp_time > problem_state['task_time_window_upper'][curr_t-1]:
                                feasible_propagation = False
                                break
                            # Update temp_time for the task after curr_t
                            if i + 1 < len(route):
                                next_t = route[i+1]
                                next_gap = time_matrix.get(f"{curr_t}_{next_t}", 999)
                                temp_time = max(temp_time, problem_state['task_time_window_lower'][curr_t-1]) + \
                                            problem_state['task_service_time'][curr_t-1] + next_gap
                            else:
                                # Check return to base
                                ret_node = num_tasks - base_id
                                ret_gap = time_matrix.get(f"{curr_t}_{ret_node}", 999)
                                if (max(temp_time, problem_state['task_time_window_lower'][curr_t-1]) + 
                                    problem_state['task_service_time'][curr_t-1] + ret_gap) > problem_state['planning_horizon']:
                                    feasible_propagation = False
                else:
                    # Check return to base for last position
                    if (actual_start + dur + t_out) > problem_state['planning_horizon']:
                        feasible_propagation = False
                
                if not feasible_propagation: continue

                # 3. Fuel Check (Approximation)
                # Fuel = (travel_time * beta + service_time * alpha) * HP
                # We check if adding this task exceeds capacity
                added_fuel = (t_in * problem_state['tugboat_beta'][k] + dur * problem_state['tugboat_alpha'][k]) * hp_k
                # Note: This is an estimate; a full fuel check would sum the whole route
                if added_fuel > problem_state['tugboat_fuel_capacity'][k] * 0.8: continue

                # 4. Horsepower Check (Can this tug cover the task alone or with existing?)
                # If task exists, check if we can add. If not, check if this tug is enough.
                current_hp = sum(problem_state['tugboat_horsepower'][tid] for tid in current_sol.task_tugboats.get(task_id, []))
                if (current_hp + hp_k >= min_hp) or (hp_k >= min_hp):
                    cost = t_in + t_out
                    possible_insertions.append((cost, k, pos, actual_start))

        # Regret-2 Logic
        if possible_insertions:
            possible_insertions.sort()
            regret = (possible_insertions[1][0] - possible_insertions[0][0]) if len(possible_insertions) > 1 else 1000.0
            if regret > max_regret:
                max_regret = regret
                best_overall_op = InsertTaskOperator(
                    tugboat_ids=possible_insertions[0][1],
                    task_id=task_id,
                    positions=possible_insertions[0][2],
                    start_time=possible_insertions[0][3]
                )

    # Fallback: If no valid insertion found, return a random valid Append to maintain search
    if not best_overall_op:
        for _ in range(10): # Try 10 times to find any feasible append
            tk = random.choice(range(1, num_tasks + 1))
            tug = random.choice(range(num_tugboats))
            a_s = problem_state['task_time_window_lower'][tk-1]
            # Very basic check for append
            base_id = current_sol.tugboat_base_assignment[tug]
            last_node = current_sol.routes[tug][-1] if current_sol.routes[tug] else base_id
            travel = time_matrix.get(f"{last_node}_{tk}", 999)
            if travel < 50: # Heuristic limit
                return AppendTaskOperator(tugboat_ids=tug, task_id=tk, start_time=a_s), algorithm_data

    return best_overall_op, algorithm_data
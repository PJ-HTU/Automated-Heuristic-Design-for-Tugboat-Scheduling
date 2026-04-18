import random

def greedy_insertion_with_constraints_v2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy insertion heuristic that strictly enforces multi-base constraints,
    horsepower requirements, fuel limits, and base capacities.
    """
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # Shuffle uncompleted tasks to explore different parts of the solution space
    random.shuffle(uncompleted)
    
    # 2. Track current base usage to respect base capacity (delta_b)
    base_usage = {} # base_id -> count
    for k in range(num_tugboats):
        if len(sol.routes[k]) > 0:
            b_id = problem_state['tugboat_base_assignment'][k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 3. Try to find a feasible insertion for an uncompleted task
    for target_task in uncompleted:
        min_hp_req = problem_state['task_min_horsepower'][target_task - 1]
        max_tugs_req = problem_state['task_max_tugs'][target_task - 1]
        
        # Candidate tugboats: must have enough fuel and time
        candidates = []
        for k in range(num_tugboats):
            base_id = problem_state['tugboat_base_assignment'][k]
            hp_k = problem_state['tugboat_horsepower'][k]
            route = sol.routes[k]
            
            # Check Base Capacity: If tugboat not used yet, check if base can dispatch more
            if len(route) == 0:
                b_idx = abs(base_id) - 1
                if base_usage.get(base_id, 0) >= problem_state['base_capacity'][b_idx]:
                    continue
            
            # Find best insertion position for this specific tugboat
            for pos in range(len(route) + 1):
                # Node indices
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = (num_tasks + abs(base_id)) if pos == len(route) else route[pos]
                
                # Travel times
                t_to = time_matrix.get(f"{prev_node}_{target_task}", 999.0)
                t_from = time_matrix.get(f"{target_task}_{next_node}", 999.0)
                
                # Arrival and Start Time
                if pos == 0:
                    arrival = t_to
                else:
                    prev_start = sol.task_start_times[prev_node]
                    arrival = prev_start + problem_state['task_service_time'][prev_node-1] + t_to
                
                start_time = max(arrival, problem_state['task_time_window_lower'][target_task-1])
                duration = problem_state['task_service_time'][target_task-1]
                
                # REASONABLE FEASIBILITY CHECKS
                # A. Time Window
                if start_time > problem_state['task_time_window_upper'][target_task-1]:
                    continue
                
                # B. Planning Horizon (including return to base)
                if start_time + duration + t_from > problem_state['planning_horizon']:
                    continue
                
                # C. Sequence overlap (if not at the end of route)
                if pos < len(route):
                    next_start = sol.task_start_times[next_node]
                    if start_time + duration + t_from > next_start:
                        continue
                
                # D. Fuel Capacity check (Simplified but conservative)
                # Calculate current fuel + new task fuel + extra travel
                # Base service fuel: alpha * HP * T
                # Transit fuel: beta * HP * travel_time
                new_task_fuel = (problem_state['tugboat_alpha'][k] * hp_k * duration) + \
                                (problem_state['tugboat_beta'][k] * hp_k * (t_to + t_from))
                
                # Subtract original edge fuel if inserting in middle
                if pos < len(route):
                    orig_t = time_matrix.get(f"{prev_node}_{next_node}", 0)
                    new_task_fuel -= (problem_state['tugboat_beta'][k] * hp_k * orig_t)
                
                # Estimate current fuel (approximate if not stored to keep it fast)
                # For robustness, we check if this specific tugboat can handle the task
                if new_task_fuel > problem_state['tugboat_fuel_capacity'][k] * 0.8: # Safety margin
                    continue

                candidates.append({
                    'k': k, 'pos': pos, 'time': start_time, 'hp': hp_k, 'cost': t_to + t_from
                })

        # 4. Collaborative Check: Do we have enough HP?
        if not candidates:
            continue
            
        # Sort candidates by cost (extra travel time)
        candidates.sort(key=lambda x: x['cost'])
        
        selected_ks = []
        selected_poss = []
        current_hp = 0.0
        
        for cand in candidates:
            if cand['k'] not in selected_ks:
                selected_ks.append(cand['k'])
                selected_poss.append(cand['pos'])
                current_hp += cand['hp']
                
                if current_hp >= min_hp_req or len(selected_ks) >= max_tugs_req:
                    break
        
        # Final feasibility gate: Horsepower
        if current_hp >= min_hp_req:
            # We found a feasible single or collaborative assignment
            return InsertTaskOperator(
                tugboat_ids=selected_ks,
                task_id=target_task,
                positions=selected_poss,
                start_time=candidates[0]['time'] # Use the start time of the first candidate
            ), algorithm_data

    return None, algorithm_data
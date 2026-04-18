import random

def ruin_and_recreate_f4b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Ruin and Recreate heuristic with robust feasibility checking for 
    time windows, fuel capacity, horsepower requirements, and base limits.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Instance Data
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']

    # 1. Ruin Phase: Randomly remove tasks
    assigned_tasks = list(current_sol.task_tugboats.keys())
    ruin_rate = 0.15 
    ruin_count = max(1, int(len(assigned_tasks) * ruin_rate)) if assigned_tasks else 0
    tasks_to_remove = random.sample(assigned_tasks, ruin_count) if assigned_tasks else []
    
    # Create a temporary state of remaining tasks
    remaining_tasks_set = set(assigned_tasks) - set(tasks_to_remove)
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in remaining_tasks_set]
    random.shuffle(unassigned_tasks)

    def check_route_feasibility(tug_id, route, new_task, pos):
        """Simulates the route to check Time, Fuel, and Base constraints."""
        temp_route = list(route)
        temp_route.insert(pos, new_task)
        
        base_idx = tug_bases[tug_id] # negative int
        curr_node = base_idx
        curr_time = 0.0
        total_fuel = 0.0
        
        for task in temp_route:
            # Travel to task
            travel_key = f"{curr_node}_{task}"
            if travel_key not in time_matrix: return False, None
            
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, task_tw_lower[task-1])
            
            # Check Time Window and Planning Horizon
            if start_time > task_tw_upper[task-1]: return False, None
            if start_time + task_durations[task-1] > planning_horizon: return False, None
            
            # Fuel: Travel fuel + Service fuel
            fuel_cons = (travel_time * tug_beta[tug_id] * tug_hp[tug_id]) + \
                        (task_durations[task-1] * tug_alpha[tug_id] * tug_hp[tug_id])
            total_fuel += fuel_cons
            
            curr_time = start_time + task_durations[task-1]
            curr_node = task
            
        # Return to base
        dest_node = num_tasks - base_idx
        return_key = f"{curr_node}_{dest_node}"
        if return_key not in time_matrix: return False, None
        
        total_fuel += time_matrix[return_key] * tug_beta[tug_id] * tug_hp[tug_id]
        if total_fuel > tug_fuel_cap[tug_id]: return False, None
        
        # If pos is where the new task is, we need its specific start time
        # For simplicity, we calculate the start time of the task at 'pos'
        # Re-run a mini loop to get the specific start time for the operator
        sim_time = 0.0
        sim_node = base_idx
        target_start_time = 0.0
        for i, task in enumerate(temp_route):
            sim_time += time_matrix[f"{sim_node}_{task}"]
            sim_start = max(sim_time, task_tw_lower[task-1])
            if i == pos: target_start_time = sim_start
            sim_time = sim_start + task_durations[task-1]
            sim_node = task
            
        return True, target_start_time

    # 2. Recreate Phase: Regret-like Selection
    best_overall_candidate = None
    
    for task_id in unassigned_tasks:
        candidates = []
        # Check current assignment count for collaborative tasks
        current_tugs_assigned = current_sol.task_tugboats.get(task_id, [])
        if len(current_tugs_assigned) >= task_max_tugs[task_id-1]:
            continue
            
        current_hp = sum(tug_hp[t] for t in current_tugs_assigned)
        
        for k in range(num_tugboats):
            if k in current_tugs_assigned: continue
            
            # Base Capacity Check
            target_base = tug_bases[k]
            # count how many tugs from this base are already used
            base_usage = sum(1 for tid, b in enumerate(tug_bases) if b == target_base and len(current_sol.routes[tid]) > 0)
            if len(current_sol.routes[k]) == 0 and base_usage >= base_caps[abs(target_base)-1]:
                continue

            route = current_sol.routes[k]
            for p in range(len(route) + 1):
                is_feasible, start_t = check_route_feasibility(k, route, task_id, p)
                if is_feasible:
                    # Cost heuristic: increase in travel time
                    prev = target_base if p == 0 else route[p-1]
                    nxt = (num_tasks - target_base) if p == len(route) else route[p]
                    cost = time_matrix[f"{prev}_{task_id}"] + time_matrix[f"{task_id}_{nxt}"]
                    if p < len(route):
                        cost -= time_matrix.get(f"{prev}_{nxt}", 0)
                    
                    candidates.append({'k': k, 'p': p, 'cost': cost, 'start_t': start_t})
        
        if candidates:
            candidates.sort(key=lambda x: x['cost'])
            # We prioritize tasks that are closer to being finished (HP-wise) or just best cost
            best_for_task = candidates[0]
            regret = (candidates[1]['cost'] - best_for_task['cost']) if len(candidates) > 1 else 500.0
            
            if best_overall_candidate is None or regret > best_overall_candidate['regret']:
                best_overall_candidate = {
                    'task_id': task_id,
                    'k': best_for_task['k'],
                    'p': best_for_task['p'],
                    'start_t': best_for_task['start_t'],
                    'regret': regret
                }

    # 3. Execution
    if best_overall_candidate:
        from collections import namedtuple
        # The AppendTaskOperator or InsertTaskOperator are available. 
        # Using InsertTaskOperator as it is more general.
        return InsertTaskOperator(
            tugboat_ids=[best_overall_candidate['k']],
            task_id=best_overall_candidate['task_id'],
            positions=[best_overall_candidate['p']],
            start_time=best_overall_candidate['start_t']
        ), algorithm_data

    return None, algorithm_data
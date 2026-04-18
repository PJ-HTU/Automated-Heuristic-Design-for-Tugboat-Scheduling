import math

def clark_wright_robust_f72b(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Clark-Wright Savings heuristic for MTRSP-MB.
    Prioritizes feasibility (fuel, base capacity, time windows, and horsepower) 
    while maximizing travel efficiency.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Helper: Calculate total fuel and time for a proposed route
    def check_route_feasibility(tug_idx, task_list, new_task_id, start_time_new):
        """Checks if adding new_task_id to tug_idx's route violates fuel, time, or return constraints."""
        b_idx = abs(tug_base_map[tug_idx])
        base_origin = -b_idx
        base_dest = num_tasks + b_idx
        
        # Build hypothetical sequence
        sequence = task_list + [new_task_id]
        current_time = 0.0
        total_fuel = 0.0
        prev_node = base_origin
        
        for i, t_id in enumerate(sequence):
            # Travel to task
            key = f"{prev_node}_{t_id}"
            if key not in time_matrix: return False, 0
            travel_t = time_matrix[key]
            current_time = max(current_time + travel_t, problem_state['task_time_window_lower'][t_id-1])
            
            # Check time window
            if current_time > problem_state['task_time_window_upper'][t_id-1]: return False, 0
            
            # Fuel: travel + service
            total_fuel += travel_t * beta[tug_idx] * tug_hp[tug_idx]
            total_fuel += problem_state['task_service_time'][t_id-1] * alpha[tug_idx] * tug_hp[tug_idx]
            
            current_time += problem_state['task_service_time'][t_id-1]
            prev_node = t_id

        # Return to base
        key_return = f"{sequence[-1]}_{base_dest}"
        if key_return not in time_matrix: return False, 0
        return_t = time_matrix[key_return]
        total_fuel += return_t * beta[tug_idx] * tug_hp[tug_idx]
        
        if current_time + return_t > planning_horizon: return False, 0
        if total_fuel > fuel_cap[tug_idx]: return False, 0
        
        return True, current_time - problem_state['task_service_time'][new_task_id-1]

    # 3. Track current base usage
    base_usage = {-(i+1): 0 for i in range(num_bases)}
    for k_id, route in enumerate(current_sol.routes):
        if route:
            base_usage[tug_base_map[k_id]] += 1

    # 4. Identify tasks needing more resources
    completed_tasks = current_sol.task_tugboats
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    # Also consider tasks that are "partially served" (not enough HP yet)
    underpowered_tasks = []
    for t_id, tugs in completed_tasks.items():
        current_hp = sum(tug_hp[k] for k in tugs)
        if current_hp < task_min_hp[t_id-1] and len(tugs) < task_max_tugs[t_id-1]:
            underpowered_tasks.append(t_id)

    # 5. Savings Strategy: Try to extend existing routes
    savings = []
    for k_id, route in enumerate(current_sol.routes):
        if not route: continue
        last_task = route[-1]
        b_idx = abs(tug_base_map[k_id])
        base_dest = num_tasks + b_idx
        
        for next_task in (uncompleted_tasks + underpowered_tasks):
            if next_task in route: continue
            
            key_last_next = f"{last_task}_{next_task}"
            key_last_base = f"{last_task}_{base_dest}"
            if key_last_next in time_matrix and key_last_base in time_matrix:
                # Saving = (Last->Base) - (Last->Next)
                s_val = time_matrix[key_last_base] - time_matrix[key_last_next]
                savings.append((k_id, next_task, s_val))

    savings.sort(key=lambda x: x[2], reverse=True)

    for k_id, t_id, val in savings:
        is_feasible, start_t = check_route_feasibility(k_id, current_sol.routes[k_id], t_id, 0)
        if is_feasible:
            # If task is already served, we must ensure start times align for collaboration
            if t_id in completed_tasks:
                if abs(current_sol.task_start_times[t_id] - start_t) > 0.001:
                    continue # Collaboration requires synchronized start
            return AppendTaskOperator(k_id, t_id, start_t), algorithm_data

    # 6. Fallback: Start new routes for uncompleted tasks
    for t_id in (uncompleted_tasks + underpowered_tasks):
        for k_id, b_val in enumerate(tug_base_map):
            # Only if tug is idle and base has capacity
            if not current_sol.routes[k_id]:
                if base_usage[b_val] >= base_cap[abs(b_val)-1]: continue
                
                is_feasible, start_t = check_route_feasibility(k_id, [], t_id, 0)
                if is_feasible:
                    if t_id in completed_tasks:
                        if abs(current_sol.task_start_times[t_id] - start_t) > 0.001:
                            continue
                    return AppendTaskOperator(k_id, t_id, start_t), algorithm_data

    return None, algorithm_data
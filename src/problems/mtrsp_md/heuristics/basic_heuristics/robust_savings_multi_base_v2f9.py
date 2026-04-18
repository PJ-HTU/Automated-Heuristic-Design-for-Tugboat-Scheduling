import math

def robust_savings_multi_base_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Multi-Base Savings heuristic with strict feasibility checks for 
    fuel, base capacity, and planning horizons.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    task_min_hp = problem_state['task_min_horsepower']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    lower_tw = problem_state['task_time_window_lower']
    upper_tw = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_caps = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    def check_feasibility(t_id, task_id, proposed_start):
        """Checks if assigning tugboat t_id to task_id at proposed_start is feasible."""
        base_node = tugboat_base_assignment[t_id]
        dest_node = num_tasks + abs(base_node)
        route = current_sol.routes[t_id]
        
        # 1. Base Capacity Check (Constraint C7/C8)
        # If starting a new route, check if base is at capacity
        if not route:
            base_idx = abs(base_node) - 1
            current_dispatched = sum(1 for k, b in enumerate(tugboat_base_assignment) 
                                   if b == base_node and len(current_sol.routes[k]) > 0)
            if current_dispatched >= base_caps[base_idx]:
                return False, 0

        # 2. Time Propagation & Window Check (C10, C12, C13)
        if not route:
            arrival = time_matrix.get(f"{base_node}_{task_id}", 9999)
        else:
            prev_task = route[-1]
            arrival = current_sol.task_start_times[prev_task] + service_times[prev_task-1] + \
                      time_matrix.get(f"{prev_task}_{task_id}", 9999)
        
        actual_start = max(arrival, lower_tw[task_id-1], proposed_start)
        if actual_start > upper_tw[task_id-1]:
            return False, 0
        
        # 3. Return to Base & Planning Horizon (C11)
        finish_time = actual_start + service_times[task_id-1]
        return_time = finish_time + time_matrix.get(f"{task_id}_{dest_node}", 9999)
        if return_time > planning_horizon:
            return False, 0

        # 4. Fuel Capacity Check (C14)
        # Calculate fuel for the entire new proposed route
        total_fuel = 0
        curr_node = base_node
        temp_route = route + [task_id]
        
        # Fuel for legs
        for i, node in enumerate(temp_route):
            # Travel to node
            travel_time = time_matrix.get(f"{curr_node}_{node}", 9999)
            total_fuel += travel_time * beta[t_id] * tugboat_hp[t_id]
            # Service at node
            total_fuel += service_times[node-1] * alpha[t_id] * tugboat_hp[t_id]
            curr_node = node
        
        # Return leg
        total_fuel += time_matrix.get(f"{curr_node}_{dest_node}", 9999) * beta[t_id] * tugboat_hp[t_id]
        
        if total_fuel > fuel_cap[t_id]:
            return False, 0
            
        return True, actual_start

    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Collaborative Support Logic: Try to complete tasks already in progress
    for t_id in uncompleted_tasks:
        assigned = current_sol.task_tugboats.get(t_id, [])
        if assigned:
            current_hp = sum(tugboat_hp[k] for k in assigned)
            if current_hp < task_min_hp[t_id-1] and len(assigned) < task_max_tugs[t_id-1]:
                fixed_start = current_sol.task_start_times[t_id]
                for k in range(num_tugboats):
                    if k not in assigned:
                        feasible, _ = check_feasibility(k, t_id, fixed_start)
                        if feasible:
                            return AppendTaskOperator(tugboat_ids=k, task_id=t_id, start_time=fixed_start), algorithm_data

    # 4. Savings-based Selection
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            # Multi-base savings: S = T(B,i) + T(j,B) - T(i,j)
            for b_idx in range(1, num_bases + 1):
                b_node, d_node = -b_idx, num_tasks + b_idx
                s_val = time_matrix.get(f"{b_node}_{i}", 0) + time_matrix.get(f"{j}_{d_node}", 0) - time_matrix.get(f"{i}_{j}", 999)
                if s_val > 0:
                    savings.append(((i, j), b_node, s_val))
    
    savings.sort(key=lambda x: x[2], reverse=True)

    for (task_i, task_j), b_node, _ in savings:
        eligible_tugs = [k for k, b in enumerate(tugboat_base_assignment) if b == b_node]
        for k in eligible_tugs:
            route = current_sol.routes[k]
            target = None
            if not route: target = task_i
            elif route[-1] == task_i: target = task_j
            
            if target and target in uncompleted_tasks:
                feasible, start = check_feasibility(k, target, 0)
                if feasible:
                    return AppendTaskOperator(tugboat_ids=k, task_id=target, start_time=start), algorithm_data

    # 5. Robust Fallback: Earliest Task / Power Tug
    uncompleted_tasks.sort(key=lambda t: lower_tw[t-1])
    for t_id in uncompleted_tasks:
        # Try tugboats in order of HP to satisfy minimum requirements faster
        for k in sorted(range(num_tugboats), key=lambda x: tugboat_hp[x], reverse=True):
            feasible, start = check_feasibility(k, t_id, 0)
            if feasible:
                return AppendTaskOperator(tugboat_ids=k, task_id=t_id, start_time=start), algorithm_data

    return None, algorithm_data
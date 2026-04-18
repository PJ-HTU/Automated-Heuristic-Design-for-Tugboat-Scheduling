import math

def clarke_wright_savings_fixed_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-Wright Savings heuristic with strict feasibility checks for:
    1. Fuel capacity (C14)
    2. Base dispatch capacity (C7)
    3. Return-to-base timing (Planning Horizon)
    4. Multi-base home constraints (C4/C9)
    """
    # Extract Input Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # Identify unassigned tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper to calculate current fuel consumption of a tugboat
    def get_current_fuel(k):
        route = current_sol.routes[k]
        b_idx = tug_base[k]
        dest_node = num_tasks + abs(b_idx)
        fuel = 0.0
        curr = b_idx
        for task_id in route:
            # Transit to task
            dist_time = time_matrix.get(f"{curr}_{task_id}", 999)
            fuel += dist_time * tug_beta[k] * tug_hp[k]
            # Service fuel
            fuel += duration[task_id-1] * tug_alpha[k] * tug_hp[k]
            curr = task_id
        # Note: Return fuel is calculated dynamically during feasibility check
        return fuel

    # Calculate base usage
    base_usage = {}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b = tug_base[k]
            base_usage[b] = base_usage.get(b, 0) + 1

    savings_list = []
    for k in range(num_tugboats):
        b_idx = tug_base[k]
        dest_node = num_tasks + abs(b_idx)
        route = current_sol.routes[k]
        last_node = route[-1] if route else b_idx
        
        # Check Base Capacity (C7) - if route empty, we are starting a new dispatch
        if not route:
            if base_usage.get(b_idx, 0) >= base_cap[abs(b_idx)-1]:
                continue

        curr_fuel = get_current_fuel(k)
        
        for j in unassigned_tasks:
            # 1. Time Propagation Check (C12/C13)
            travel_time = time_matrix.get(f"{last_node}_{j}", 999)
            if last_node < 0:
                arrival_time = travel_time
            else:
                arrival_time = current_sol.task_start_times[last_node] + duration[last_node-1] + travel_time
            
            if arrival_time > tw_upper[j-1]:
                continue
            
            start_time = max(arrival_time, tw_lower[j-1])
            finish_time = start_time + duration[j-1]
            
            # 2. Return-to-Base Time Check (C11)
            return_time = time_matrix.get(f"{j}_{dest_node}", 999)
            if finish_time + return_time > horizon:
                continue
                
            # 3. Fuel Capacity Check (C14)
            added_transit_fuel = travel_time * tug_beta[k] * tug_hp[k]
            added_service_fuel = duration[j-1] * tug_alpha[k] * tug_hp[k]
            added_return_fuel = return_time * tug_beta[k] * tug_hp[k]
            
            if curr_fuel + added_transit_fuel + added_service_fuel + added_return_fuel > tug_fuel_cap[k]:
                continue

            # 4. Savings Calculation
            # S = Cost(Base->j->Base) + Cost(Base->Last) - Cost(Base->Last->j->Base)
            cost_return_old = time_matrix.get(f"{last_node}_{dest_node}", 0) if last_node > 0 else 0
            cost_out_j = time_matrix.get(f"{b_idx}_{j}", 999)
            cost_direct = travel_time
            savings = (cost_return_old + cost_out_j) - cost_direct
            
            savings_list.append({
                'k': k, 'j': j, 'savings': savings, 'start': start_time, 'hp': tug_hp[k]
            })

    if not savings_list:
        return None, algorithm_data

    savings_list.sort(key=lambda x: x['savings'], reverse=True)
    
    for entry in savings_list:
        k, j, t_start = entry['k'], entry['j'], entry['start']
        
        # Check Horsepower Requirement (C2)
        if entry['hp'] >= task_min_hp[j-1]:
            return AppendTaskOperator(tugboat_ids=[k], task_id=j, start_time=t_start), algorithm_data
        else:
            # Collaborative Logic: Look for a second tugboat that is idle and compatible
            required_hp = task_min_hp[j-1] - entry['hp']
            for k2 in range(num_tugboats):
                if k2 == k or len(current_sol.routes[k2]) > 0: continue
                if tug_hp[k2] < required_hp: continue
                
                # Check base cap for k2
                b2 = tug_base[k2]
                if base_usage.get(b2, 0) >= base_cap[abs(b2)-1]: continue
                
                # Check k2 reachability
                k2_travel = time_matrix.get(f"{b2}_{j}", 999)
                k2_dest = num_tasks + abs(b2)
                k2_return = time_matrix.get(f"{j}_{k2_dest}", 999)
                
                sync_start = max(t_start, k2_travel)
                if sync_start <= tw_upper[j-1] and (sync_start + duration[j-1] + k2_return <= horizon):
                    # Fuel check for k2
                    k2_fuel = (k2_travel + k2_return) * tug_beta[k2] * tug_hp[k2] + duration[j-1] * tug_alpha[k2] * tug_hp[k2]
                    if k2_fuel <= tug_fuel_cap[k2]:
                        return AppendTaskOperator(tugboat_ids=[k, k2], task_id=j, start_time=sync_start), algorithm_data

    return None, algorithm_data
import math

def robust_bottleneck_greedy_v4_m2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Greedy Bottleneck Heuristic with rigorous feasibility checks.
    Ensures constraints on Base Capacity, Fuel Capacity, and Return-to-Origin are met.
    """
    # 1. Extract parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())

    # 2. Track Resource Usage
    # Current tugboat status
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats 
    tug_fuel_used = [0.0] * num_tugboats
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}

    for k in range(num_tugboats):
        home_base = tug_base[k]
        route = current_sol.routes[k]
        if not route:
            tug_locs[k] = home_base
            tug_times[k] = 0.0
            tug_fuel_used[k] = 0.0
        else:
            base_usage[home_base] += 1
            curr_pos = home_base
            curr_time = 0.0
            fuel = 0.0
            for task in route:
                # Travel to task
                t_travel = time_matrix.get(f"{curr_pos}_{task}", 1e6)
                fuel += t_travel * tug_beta[k] * tug_hp[k]
                # Start task
                start_t = current_sol.task_start_times[task]
                # Service
                fuel += service_times[task-1] * tug_alpha[k] * tug_hp[k]
                curr_time = start_t + service_times[task-1]
                curr_pos = task
            tug_locs[k] = curr_pos
            tug_times[k] = curr_time
            tug_fuel_used[k] = fuel

    # 3. Identify and Rank Uncompleted Tasks
    uncompleted = []
    for i in range(1, num_tasks + 1):
        if i not in completed_tasks:
            tw_width = tw_upper[i-1] - tw_lower[i-1]
            # Priority: High HP demand and tight time windows
            priority = task_min_hp[i-1] / (tw_width + 0.5)
            uncompleted.append((i, priority))
    
    uncompleted.sort(key=lambda x: x[1], reverse=True)

    # 4. Greedy Assignment with Feasibility Gates
    for task_id, _ in uncompleted:
        req_hp = task_min_hp[task_id-1]
        max_v = task_max_tugs[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base[k]
            # Gate 1: Base Capacity (if tugboat is starting its first task)
            if not current_sol.routes[k] and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
            
            # Gate 2: Reachability & Time Window
            travel_to = time_matrix.get(f"{tug_locs[k]}_{task_id}", 1e6)
            arrival = max(tug_times[k] + travel_to, tw_lower[task_id-1])
            
            if arrival > tw_upper[task_id-1]:
                continue
            
            # Gate 3: Planning Horizon
            finish_time = arrival + service_times[task_id-1]
            if finish_time > planning_horizon:
                continue
                
            # Gate 4: Fuel & Return to Base (Mandatory check)
            # Must return to base n+abs(home_base)
            dest_node = num_tasks + abs(home_base)
            travel_back = time_matrix.get(f"{task_id}_{dest_node}", 1e6)
            
            fuel_transit = (travel_to + travel_back) * tug_beta[k] * tug_hp[k]
            fuel_service = service_times[task_id-1] * tug_alpha[k] * tug_hp[k]
            
            if tug_fuel_used[k] + fuel_transit + fuel_service > tug_fuel_cap[k]:
                continue
            
            if finish_time + travel_back > planning_horizon:
                continue

            candidates.append({
                'id': k,
                'arrival': arrival,
                'hp': tug_hp[k]
            })
            
        # Try to form a team
        candidates.sort(key=lambda x: x['arrival'])
        selected_ids = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_ids.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_ids) <= max_v:
                    # Final check: can all selected tugs actually start at latest_start?
                    # (This handles the collaborative synchronization)
                    feasible_team = True
                    for tid in selected_ids:
                        # Re-check fuel and time with the synchronized start time
                        home_b = tug_base[tid]
                        dest_n = num_tasks + abs(home_b)
                        t_back = time_matrix.get(f"{task_id}_{dest_n}", 1e6)
                        if latest_start + service_times[task_id-1] + t_back > planning_horizon:
                            feasible_team = False
                            break
                    
                    if feasible_team:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=task_id,
                            start_time=latest_start
                        ), algorithm_data
                break
                
    return None, algorithm_data
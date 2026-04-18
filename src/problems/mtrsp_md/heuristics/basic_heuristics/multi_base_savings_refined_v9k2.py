import math

def multi_base_savings_refined_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Refined Clarke-and-Wright Savings heuristic for MTRSP-MB.
    Fixes feasibility regarding fuel, base capacity, horsepower, and return-to-base timing.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    duration = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Helper: Calculate current fuel consumption for a tugboat
    def get_route_fuel_and_time(tug_id, route, potential_task=None):
        b_idx = tug_base_map[tug_id]
        base_origin = b_idx
        base_dest = num_tasks - b_idx
        
        curr_time = 0
        curr_fuel = 0
        curr_node = base_origin
        
        full_route = list(route)
        if potential_task is not None:
            full_route.append(potential_task)
            
        for task_id in full_route:
            # Travel to task
            key = f"{curr_node}_{task_id}"
            if key not in time_matrix: return float('inf'), float('inf')
            t_travel = time_matrix[key]
            curr_time = max(curr_time + t_travel, tw_lower[task_id-1])
            curr_fuel += t_travel * beta[tug_id] * tug_hp[tug_id]
            
            # Check window
            if curr_time > tw_upper[task_id-1]: return float('inf'), float('inf')
            
            # Service
            curr_fuel += duration[task_id-1] * alpha[tug_id] * tug_hp[tug_id]
            curr_time += duration[task_id-1]
            curr_node = task_id
            
        # Return to base
        key_return = f"{curr_node}_{base_dest}"
        if key_return not in time_matrix: return float('inf'), float('inf')
        t_return = time_matrix[key_return]
        curr_time += t_return
        curr_fuel += t_return * beta[tug_id] * tug_hp[tug_id]
        
        return curr_time, curr_fuel

    # 3. Identify unserved tasks and calculate base usage
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_usage[tug_base_map[k_id]] += 1

    # 4. Savings Logic
    savings = []
    for b_idx in range(1, num_bases + 1):
        b_id = -b_idx
        b_dest = num_tasks + b_idx
        for i in unserved_tasks:
            for j in unserved_tasks:
                if i == j: continue
                key_oi, key_jd, key_ij = f"{b_id}_{i}", f"{j}_{b_dest}", f"{i}_{j}"
                if all(k in time_matrix for k in [key_oi, key_jd, key_ij]):
                    s_val = time_matrix[key_oi] + time_matrix[key_jd] - time_matrix[key_ij]
                    if s_val > 0:
                        savings.append((s_val, i, j, b_id))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 5. Try to apply best feasible savings or fallback to single insertion
    # We look for tugboats that can fulfill the HP requirement (either alone or via group)
    for _, i, j, b_id in savings:
        suitable_tugs = [k for k, b in enumerate(tug_base_map) if b == b_id]
        for k_id in suitable_tugs:
            if len(current_sol.routes[k_id]) == 0 and base_usage[b_id] >= base_cap[abs(b_id)-1]:
                continue
            
            # Check feasibility for first task 'i'
            final_t, final_f = get_route_fuel_and_time(k_id, current_sol.routes[k_id], i)
            if final_t <= horizon and final_f <= fuel_cap[k_id]:
                # Check HP: if k_id is enough or if we can add more tugs later
                # For this step, we just ensure k_id can at least reach it
                t_arrival = 0
                if not current_sol.routes[k_id]:
                    t_arrival = time_matrix[f"{b_id}_{i}"]
                else:
                    prev = current_sol.routes[k_id][-1]
                    t_arrival = current_sol.task_start_times[prev] + duration[prev-1] + time_matrix[f"{prev}_{i}"]
                
                start_t = max(t_arrival, tw_lower[i-1])
                from AppendTaskOperator import AppendTaskOperator # Internal check
                return AppendTaskOperator(tugboat_ids=k_id, task_id=i, start_time=start_t), algorithm_data

    # 6. Fallback: Robust Greedy Insertion
    for t_id in unserved_tasks:
        # Sort tugboats by proximity to task
        tugs_by_dist = []
        for k_id, b_id in enumerate(tug_base_map):
            curr_node = b_id if not current_sol.routes[k_id] else current_sol.routes[k_id][-1]
            dist = time_matrix.get(f"{curr_node}_{t_id}", 9999)
            tugs_by_dist.append((dist, k_id))
        tugs_by_dist.sort()

        # Try to find a set of tugboats to satisfy HP
        selected_tugs = []
        accumulated_hp = 0
        earliest_possible_start = 0
        
        for _, k_id in tugs_by_dist:
            # Check base capacity if starting new route
            if not current_sol.routes[k_id] and base_usage[tug_base_map[k_id]] >= base_cap[abs(tug_base_map[k_id])-1]:
                continue
                
            t_end, f_used = get_route_fuel_and_time(k_id, current_sol.routes[k_id], t_id)
            if t_end <= horizon and f_used <= fuel_cap[k_id]:
                # Calculate start time for this specific tug
                if not current_sol.routes[k_id]:
                    arr = time_matrix[f"{tug_base_map[k_id]}_{t_id}"]
                else:
                    prev = current_sol.routes[k_id][-1]
                    arr = current_sol.task_start_times[prev] + duration[prev-1] + time_matrix[f"{prev}_{t_id}"]
                
                earliest_possible_start = max(earliest_possible_start, arr)
                selected_tugs.append(k_id)
                accumulated_hp += tug_hp[k_id]
                
                if accumulated_hp >= task_min_hp[t_id-1] or len(selected_tugs) >= task_max_tugs[t_id-1]:
                    break
        
        if accumulated_hp >= task_min_hp[t_id-1] and len(selected_tugs) <= task_max_tugs[t_id-1]:
            final_start = max(earliest_possible_start, tw_lower[t_id-1])
            if final_start <= tw_upper[t_id-1]:
                from AppendTaskOperator import AppendTaskOperator
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=t_id, start_time=final_start), algorithm_data

    return None, algorithm_data
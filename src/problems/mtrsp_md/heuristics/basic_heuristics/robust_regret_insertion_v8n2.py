import math

def robust_regret_insertion_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Regret-2 Insertion Heuristic for MTRSP-MB.
    Fixes feasibility issues by strictly validating time windows, fuel constraints, 
    and return-to-base requirements for all involved tugboats.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    t_lower = problem_state['task_time_window_lower']
    t_upper = problem_state['task_time_window_upper']
    t_service = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_f_max = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    sol = problem_state['current_solution']
    
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    def get_route_stats(tug_idx, route_candidate):
        """Validates if a specific route for a tugboat is feasible (Time & Fuel)."""
        base_id = tug_base[tug_idx]
        dest_node = num_tasks - base_id
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(base_id)
        task_times = {}

        for node in route_candidate:
            # Travel to task
            travel_key = f"{curr_node}_{node}"
            if travel_key not in time_matrix: return None, None
            t_travel = time_matrix[travel_key]
            
            arrival = curr_time + t_travel
            start = max(arrival, t_lower[node-1])
            
            # Time Window Check
            if start > t_upper[node-1]: return None, None
            
            # Fuel: Travel + Service
            fuel_travel = t_travel * tug_beta[tug_idx] * tug_hp[tug_idx]
            fuel_service = t_service[node-1] * tug_alpha[tug_idx] * tug_hp[tug_idx]
            curr_fuel += (fuel_travel + fuel_service)
            
            curr_time = start + t_service[node-1]
            task_times[node] = start
            curr_node = str(node)

        # Return to base
        final_travel_key = f"{curr_node}_{dest_node}"
        if final_travel_key not in time_matrix: return None, None
        t_to_base = time_matrix[final_travel_key]
        curr_fuel += t_to_base * tug_beta[tug_idx] * tug_hp[tug_idx]
        curr_time += t_to_base
        
        if curr_time > planning_horizon or curr_fuel > tug_f_max[tug_idx]:
            return None, None
        
        return task_times, curr_fuel

    regret_scores = []
    
    for task_id in uncompleted_tasks:
        valid_options = [] # List of (cost, operator)
        
        # Try every tugboat as a potential lead
        for k in range(num_tugboats):
            base_id = tug_base[k]
            orig_route = sol.routes[k]
            
            for pos in range(len(orig_route) + 1):
                new_route = orig_route[:pos] + [task_id] + orig_route[pos:]
                task_times, fuel_usage = get_route_stats(k, new_route)
                
                if task_times is None: continue
                
                start_time = task_times[task_id]
                assigned_tugs = [k]
                current_hp = tug_hp[k]
                helper_ops = [] # (tug_id, pos, start_time)
                
                # Collaborative Check
                if current_hp < task_min_hp[task_id-1]:
                    # Find helpers among other tugboats
                    for ok in range(num_tugboats):
                        if ok == k or len(assigned_tugs) >= task_max_tugs[task_id-1]: break
                        
                        # Check if ok can append task_id to its current route and still be feasible
                        # For simplicity and feasibility, helpers append to the end of their current route
                        h_route = sol.routes[ok] + [task_id]
                        h_times, _ = get_route_stats(ok, h_route)
                        
                        if h_times and h_times[task_id] <= start_time:
                            # Helper must be able to start at the lead tug's start_time or earlier
                            # We force synchronization: both must be there by 'start_time'
                            assigned_tugs.append(ok)
                            current_hp += tug_hp[ok]
                            helper_ops.append((ok, len(sol.routes[ok])))
                    
                if current_hp >= task_min_hp[task_id-1]:
                    # Calculation of marginal cost (Fuel-based)
                    cost = fuel_usage # Simplified: use total fuel of the lead tug as proxy
                    
                    if len(assigned_tugs) == 1:
                        op = InsertTaskOperator(k, task_id, pos, start_time)
                    else:
                        t_ids = [k] + [h[0] for h in helper_ops]
                        positions = [pos] + [h[1] for h in helper_ops]
                        op = InsertTaskOperator(t_ids, task_id, positions, start_time)
                    
                    valid_options.append((cost, op))
        
        if not valid_options:
            continue
            
        valid_options.sort(key=lambda x: x[0])
        best_cost = valid_options[0][0]
        second_best = valid_options[1][0] if len(valid_options) > 1 else best_cost + 5000.0
        
        regret_scores.append((second_best - best_cost, task_id, valid_options[0][1]))

    if not regret_scores:
        return None, algorithm_data
    
    # Select task with maximum regret
    regret_scores.sort(key=lambda x: x[0], reverse=True)
    return regret_scores[0][2], algorithm_data
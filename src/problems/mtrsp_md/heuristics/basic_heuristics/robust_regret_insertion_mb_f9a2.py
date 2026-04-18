import math

def robust_regret_insertion_mb_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a feasibility-guaranteed Regret-2 Insertion Heuristic for MTRSP-MB.
    Fixes: Fuel constraints, Base capacity limits, and Global time propagation in routes.
    """
    # 1. Extract problem constraints
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper: Calculate total fuel for a route
    def calculate_route_fuel(tug_idx, route):
        if not route: return 0.0
        base_id = tugboat_base[tug_idx]
        dest_node = num_tasks - base_id
        fuel = 0.0
        curr_node = base_id
        
        for i, task_id in enumerate(route):
            # Travel to task
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: return float('inf')
            dist_time = time_matrix[travel_key]
            fuel += dist_time * tugboat_beta[tug_idx] * tugboat_hp[tug_idx]
            # Service fuel
            fuel += task_service_time[task_id-1] * tugboat_alpha[tug_idx] * tugboat_hp[tug_idx]
            curr_node = task_id
            
        # Return to base
        return_key = f"{curr_node}_{dest_node}"
        if return_key not in time_matrix: return float('inf')
        fuel += time_matrix[return_key] * tugboat_beta[tug_idx] * tugboat_hp[tug_idx]
        return fuel

    # Pre-calculate base utilization
    base_usage = {}
    for tug_idx, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b = tugboat_base[tug_idx]
            base_usage[b] = base_usage.get(b, 0) + 1

    task_regrets = []

    for task_id in unassigned_tasks:
        insertion_options = []
        
        for k in range(num_tugboats):
            # Check Base Capacity (C7) if this is a new route
            base_id = tugboat_base[k]
            is_new_route = (len(current_sol.routes[k]) == 0)
            if is_new_route:
                # base_id is negative, convert to index for base_capacity list (0 to p-1)
                base_idx = abs(base_id) - 1
                if base_usage.get(base_id, 0) >= base_capacity[base_idx]:
                    continue

            # Check if tugboat alone can handle HP (Simple heuristic logic)
            if tugboat_hp[k] < task_min_hp[task_id-1]:
                continue

            route = current_sol.routes[k]
            for pos in range(len(route) + 1):
                temp_route = route[:pos] + [task_id] + route[pos:]
                
                # Time Propagation Check
                valid_time = True
                temp_start_times = {}
                curr_node = base_id
                curr_time = 0.0
                
                for r_task in temp_route:
                    travel_key = f"{curr_node}_{r_task}"
                    if travel_key not in time_matrix:
                        valid_time = False; break
                    
                    arrival = curr_time + time_matrix[travel_key]
                    start = max(arrival, task_tw_lower[r_task-1])
                    
                    if start > task_tw_upper[r_task-1] or (start + task_service_time[r_task-1]) > planning_horizon:
                        valid_time = False; break
                    
                    temp_start_times[r_task] = start
                    curr_time = start + task_service_time[r_task-1]
                    curr_node = r_task
                
                if not valid_time: continue
                
                # Return to base check
                dest_node = num_tasks - base_id
                return_key = f"{curr_node}_{dest_node}"
                if return_key not in time_matrix or (curr_time + time_matrix[return_key]) > planning_horizon:
                    continue
                
                # Fuel Check (C14)
                if calculate_route_fuel(k, temp_route) > tugboat_fuel_cap[k]:
                    continue
                
                # Calculate Cost (Marginal Increase in Travel Time)
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = (num_tasks - base_id) if pos == len(route) else route[pos]
                
                cost = time_matrix[f"{prev_node}_{task_id}"] + time_matrix[f"{task_id}_{next_node}"]
                if f"{prev_node}_{next_node}" in time_matrix:
                    cost -= time_matrix[f"{prev_node}_{next_node}"]
                
                insertion_options.append({
                    'tugboat_ids': [k],
                    'positions': [pos],
                    'start_time': temp_start_times[task_id],
                    'cost': cost
                })

        if not insertion_options:
            continue
            
        insertion_options.sort(key=lambda x: x['cost'])
        best_option = insertion_options[0]
        regret_value = (insertion_options[1]['cost'] - best_option['cost']) if len(insertion_options) >= 2 else 1000.0
        task_regrets.append((regret_value, task_id, best_option))

    if not task_regrets:
        return None, algorithm_data
        
    task_regrets.sort(key=lambda x: x[0], reverse=True)
    _, selected_task_id, best_opt = task_regrets[0]

    return InsertTaskOperator(
        tugboat_ids=best_opt['tugboat_ids'],
        task_id=selected_task_id,
        positions=best_opt['positions'],
        start_time=best_opt['start_time']
    ), algorithm_data
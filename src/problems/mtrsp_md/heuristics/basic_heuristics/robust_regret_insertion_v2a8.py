import math

def robust_regret_insertion_v2a8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a feasibility-guaranteed Regret-2 Insertion strategy.
    Checks timing cascading effects, base capacity, and fuel limits.
    """
    # 1. Extract environment data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Pre-calculate base usage for (C7) Base Departure Capacity
    base_usage = {}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_idx = tug_base_map[k]
            base_usage[b_idx] = base_usage.get(b_idx, 0) + 1

    task_regrets = []

    for task_id in unassigned_tasks:
        possible_insertions = []
        t_min_hp = task_min_hp[task_id - 1]
        
        for k in range(num_tugboats):
            # (C2) Horsepower check
            if tug_hp[k] < t_min_hp:
                continue
            
            b_idx = tug_base_map[k]
            route = current_sol.routes[k]
            
            # (C7) Base capacity check: if tugboat not used yet, check if base can send more
            if len(route) == 0:
                # base_capacity is list indexed 0 to p-1, b_idx is -1 to -p
                if base_usage.get(b_idx, 0) >= base_capacity[abs(b_idx) - 1]:
                    continue

            origin_node = str(b_idx)
            dest_node = str(num_tasks + abs(b_idx))

            for pos in range(len(route) + 1):
                # Build test route
                test_route = route[:pos] + [task_id] + route[pos:]
                
                # Forward Simulation for Timing and Fuel
                current_time = 0.0
                current_fuel = 0.0
                feasible = True
                temp_start_times = {}
                
                prev_node = origin_node
                for node in test_route:
                    # Travel to task
                    travel_key = f"{prev_node}_{node}"
                    if travel_key not in time_matrix:
                        feasible = False; break
                    
                    arrival_time = current_time + time_matrix[travel_key]
                    start_time = max(arrival_time, tw_lower[node-1])
                    
                    # (C10) Time Window and (C11) Planning Horizon
                    if start_time > tw_upper[node-1] or (start_time + service_times[node-1]) > planning_horizon:
                        feasible = False; break
                    
                    # Fuel: Transit + Service
                    dist_fuel = time_matrix[travel_key] * tug_beta[k] * tug_hp[k]
                    serv_fuel = service_times[node-1] * tug_alpha[k] * tug_hp[k]
                    current_fuel += (dist_fuel + serv_fuel)
                    
                    temp_start_times[node] = start_time
                    current_time = start_time + service_times[node-1]
                    prev_node = str(node)
                
                if not feasible: continue
                
                # Check return to base (C14)
                return_key = f"{prev_node}_{dest_node}"
                if return_key not in time_matrix: continue
                
                current_fuel += time_matrix[return_key] * tug_beta[k] * tug_hp[k]
                if current_fuel > tug_fuel_cap[k]:
                    continue
                
                # If feasible, calculate cost (insertion increases total route duration)
                cost = current_time + time_matrix[return_key]
                possible_insertions.append((cost, k, pos, temp_start_times[task_id]))

        if not possible_insertions:
            continue
            
        possible_insertions.sort(key=lambda x: x[0])
        
        if len(possible_insertions) == 1:
            regret = 1e6 # High priority
        else:
            regret = possible_insertions[1][0] - possible_insertions[0][0]
        
        task_regrets.append((regret, task_id, possible_insertions[0]))

    if not task_regrets:
        return None, algorithm_data

    # Sort tasks by regret descending
    task_regrets.sort(key=lambda x: x[0], reverse=True)
    _, best_task_id, (_, best_tug_id, best_pos, best_start) = task_regrets[0]

    from typing import Union
    return InsertTaskOperator(
        tugboat_ids=[best_tug_id],
        task_id=best_task_id,
        positions=[best_pos],
        start_time=best_start
    ), algorithm_data
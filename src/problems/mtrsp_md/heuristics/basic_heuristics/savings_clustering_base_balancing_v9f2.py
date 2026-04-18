import math

def savings_clustering_base_balancing_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Savings-based Clustering strategy for MTRSP-MB.
    Focuses on global route connectivity and base load balancing.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    base_cap = problem_state['base_capacity']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix (Modified for Multi-Base)
    # Savings S(i, j) = Time(Base, i) + Time(j, Base) - Time(i, j)
    # Since it's multi-base, we calculate relative to a task's 'natural' base
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # Use average base distance as a proxy for global savings
            # Or specifically the base assigned to a candidate tugboat
            # For simplicity in selection, we look at the gap between sequential service
            key_ij = f"{i}_{j}"
            if key_ij in time_matrix:
                # Heuristic savings: prioritizing tasks with tight windows and short travel
                s_val = (tw_upper[i-1] + tw_upper[j-1]) / (time_matrix[key_ij] + 0.1)
                savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Base Load Balancing: Monitor current base utilization
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for tug_id, route in enumerate(current_sol.routes):
        if route:
            b = tug_base_map[tug_id]
            base_usage[b] += 1

    # 5. Iterative Clustering and Insertion
    for _, task_i, task_j in savings:
        # Check if task_i can be appended to any route
        for tug_id in range(num_tugboats):
            home_base = tug_base_map[tug_id]
            
            # Base capacity check
            if not current_sol.routes[tug_id] and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
                
            route = current_sol.routes[tug_id]
            
            # Determine last node and time
            if not route:
                last_node = home_base
                arrival_time = 0.0
            else:
                last_node = route[-1]
                arrival_time = current_sol.task_start_times[last_node] + serv_time[last_node-1]

            # Check reachability for task_i
            travel_key = f"{last_node}_{task_i}"
            if travel_key not in time_matrix:
                continue
                
            travel_time = time_matrix[travel_key]
            earliest_start = max(tw_lower[task_i-1], arrival_time + travel_time)
            
            if earliest_start <= tw_upper[task_i-1]:
                # Check Horsepower requirement (Coalition Building)
                needed_hp = task_min_hp[task_i-1]
                available_tugboats = []
                
                # Simple check: can this tugboat help?
                if tug_hp[tug_id] >= needed_hp:
                    # Single tugboat enough
                    return AppendTaskOperator(tug_id, task_i, earliest_start), algorithm_data
                else:
                    # Needs collaboration - look for other tugs free at this time
                    # Logic: Find tugs at the same base or nearby to form a cluster
                    potential_cluster = [tug_id]
                    current_hp = tug_hp[tug_id]
                    
                    for other_tug in range(num_tugboats):
                        if other_tug == tug_id: continue
                        if len(potential_cluster) >= task_max_tugs[task_i-1]: break
                        
                        # Rough availability check
                        if not current_sol.routes[other_tug]:
                            potential_cluster.append(other_tug)
                            current_hp += tug_hp[other_tug]
                    
                    if current_hp >= needed_hp:
                        return AppendTaskOperator(potential_cluster, task_i, earliest_start), algorithm_data

    # 6. Fallback: If no high-savings pair works, try simple base-balanced assignment
    for task_id in unserved_tasks:
        for tug_id in range(num_tugboats):
            home_base = tug_base_map[tug_id]
            if not current_sol.routes[tug_id] and base_usage[home_base] < base_cap[abs(home_base)-1]:
                travel_key = f"{home_base}_{task_id}"
                if travel_key in time_matrix:
                    travel_time = time_matrix[travel_key]
                    start_time = max(tw_lower[task_id-1], travel_time)
                    if start_time <= tw_upper[task_id-1]:
                        if tug_hp[tug_id] >= task_min_hp[task_id-1]:
                            return AppendTaskOperator(tug_id, task_id, start_time), algorithm_data

    return None, algorithm_data
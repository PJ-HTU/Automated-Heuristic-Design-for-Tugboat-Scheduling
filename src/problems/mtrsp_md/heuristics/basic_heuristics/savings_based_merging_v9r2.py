import math
from typing import List, Dict, Union, Tuple

def savings_based_merging_v9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Savings-Based Merging strategy (Clarke-Wright adaptation).
    Focuses on identifying pairs of tasks that, when linked in a route, 
    maximize the reduction in travel time compared to individual base trips.
    """
    # 1. Extract Problem Data
    n = problem_state['num_tasks']
    m = problem_state['num_tugboats']
    p = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, n + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # S[i][j][k] = (Base_k -> i -> Base_k) + (Base_k -> j -> Base_k) - (Base_k -> i -> j -> Base_k)
    # This represents the travel time saved by connecting task i and j in tugboat k's route.
    savings = []
    
    for k in range(m):
        base_id = tug_base[k]
        origin = str(base_id)
        dest = str(n - base_id)
        
        for i in unserved_tasks:
            for j in unserved_tasks:
                if i == j: continue
                
                key_oi = f"{origin}_{i}"
                key_id = f"{i}_{dest}"
                key_oj = f"{origin}_{j}"
                key_jd = f"{j}_{dest}"
                key_ij = f"{i}_{j}"
                
                if all(k in time_matrix for k in [key_oi, key_id, key_oj, key_jd, key_ij]):
                    # Savings = (Time to do i separately + Time to do j separately) - (Time to do i then j)
                    # Note: Simplified to travel time savings
                    s_val = time_matrix[key_oi] + time_matrix[key_id] + time_matrix[key_oj] + time_matrix[key_jd] \
                            - (time_matrix[key_oi] + time_matrix[key_ij] + time_matrix[key_jd])
                    
                    if s_val > 0:
                        savings.append((s_val, i, j, k))
    
    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Try to apply the best feasible merge
    for s_val, i, j, k in savings:
        # Check if tugboat k is available (no route or empty route)
        if len(current_sol.routes[k]) > 0:
            continue
            
        # Check if i and j can be served by k sequentially
        base_id = tug_base[k]
        t_start_i = max(problem_state['task_time_window_lower'][i-1], time_matrix[f"{base_id}_{i}"])
        t_finish_i = t_start_i + problem_state['task_service_time'][i-1]
        
        # Check window for i
        if t_start_i > problem_state['task_time_window_upper'][i-1]:
            continue
            
        t_start_j = max(problem_state['task_time_window_lower'][j-1], t_finish_i + time_matrix[f"{i}_{j}"])
        
        # Check window for j and planning horizon
        if t_start_j > problem_state['task_time_window_upper'][j-1]:
            continue
        if t_start_j + problem_state['task_service_time'][j-1] + time_matrix[f"{j}_{n-base_id}"] > problem_state['planning_horizon']:
            continue

        # Check Horsepower (simple check: if k alone is enough or can contribute)
        # For this heuristic, we prioritize creating a route for k with at least one task if not both
        # Here we attempt to append 'i' first
        return AppendTaskOperator(tugboat_ids=k, task_id=i, start_time=t_start_i), algorithm_data

    # 5. Fallback: If no beneficial savings-merge is found, try picking the most 'isolated' task 
    # and assign the nearest available tugboat (Cluster-First logic)
    for task_id in unserved_tasks:
        for k in range(m):
            if len(current_sol.routes[k]) == 0:
                base_id = tug_base[k]
                arrival_time = time_matrix.get(f"{base_id}_{task_id}", 0)
                start_time = max(arrival_time, problem_state['task_time_window_lower'][task_id-1])
                
                if start_time <= problem_state['task_time_window_upper'][task_id-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
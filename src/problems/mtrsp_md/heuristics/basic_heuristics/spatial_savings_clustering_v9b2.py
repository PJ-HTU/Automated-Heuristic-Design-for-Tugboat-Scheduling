import math
from typing import List, Dict, Union, Tuple

def spatial_savings_clustering_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Clarke-and-Wright Savings inspired heuristic adapted for Multi-Base Tugboat Routing.
    Strategy: 
    1. Cluster uncompleted tasks to their nearest base.
    2. Calculate savings for connecting two tasks within the same base cluster.
    3. Greedily apply the best savings that respect time, horsepower, and fuel constraints.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Spatial Clustering: Map tasks to their nearest base
    task_to_base = {}
    for t_id in uncompleted_tasks:
        best_base = -1
        min_dist = float('inf')
        for b_idx in range(1, num_bases + 1):
            base_node = -b_idx
            dist = time_matrix.get(f"{base_node}_{t_id}", 999.0)
            if dist < min_dist:
                min_dist = dist
                best_base = base_node
        task_to_base[t_id] = best_base

    # 3. Calculate Savings: S_ij = d(Base, i_end) + d(j_start, Base) - d(i_end, j_start)
    # This represents the fuel/time saved by connecting task i and j.
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            base_i = task_to_base[i]
            base_j = task_to_base[j]
            if base_i != base_j: continue # Only consider savings within the same base cluster
            
            # Destination node for base b is num_tasks + abs(b)
            dest_node = num_tasks + abs(base_i)
            
            d_i_base = time_matrix.get(f"{i}_{dest_node}", 0)
            d_base_j = time_matrix.get(f"{base_i}_{j}", 0)
            d_i_j = time_matrix.get(f"{i}_{j}", 999.0)
            
            s_val = d_i_base + d_base_j - d_i_j
            if s_val > 0:
                savings.append((s_val, i, j, base_i))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to implement the best saving
    for _, i, j, base_node in savings:
        # Find tugboats at this base
        tugboats_at_base = [k for k, b in enumerate(current_sol.tugboat_base_assignment) if b == base_node]
        
        for k_id in tugboats_at_base:
            route = current_sol.routes[k_id]
            
            # Scenario: i is already at the end of a route, we try to append j
            if len(route) > 0 and route[-1] == i and j not in route:
                # Check constraints for adding j after i
                # Check Time Window
                arrival_j = current_sol.task_start_times[i] + problem_state['task_service_time'][i-1] + time_matrix.get(f"{i}_{j}", 999)
                start_j = max(arrival_j, problem_state['task_time_window_lower'][j-1])
                
                if start_j <= problem_state['task_time_window_upper'][j-1]:
                    # Check HP for task j (simplified: check if tugboat k alone can start the task)
                    # In a real collaborative scenario, we'd check total HP, but here we look for a valid Append
                    if problem_state['tugboat_horsepower'][k_id] >= problem_state['task_min_horsepower'][j-1]:
                        # Check Fuel (simplified check)
                        fuel_needed = problem_state['tugboat_beta'][k_id] * problem_state['tugboat_horsepower'][k_id] * time_matrix.get(f"{i}_{j}", 0)
                        if fuel_needed < problem_state['tugboat_fuel_capacity'][k_id] * 0.5: # Heuristic safety margin
                            return AppendTaskOperator(tugboat_ids=k_id, task_id=j, start_time=start_j), algorithm_data

    # 5. Fallback: If no savings found, initiate a new route for the most urgent task
    uncompleted_tasks.sort(key=lambda x: problem_state['task_time_window_lower'][x-1])
    for t_id in uncompleted_tasks:
        base_node = task_to_base[t_id]
        tugboats_at_base = [k for k, b in enumerate(current_sol.tugboat_base_assignment) if b == base_node]
        
        for k_id in tugboats_at_base:
            if not current_sol.routes[k_id]: # Tugboat is idle
                start_t = max(time_matrix.get(f"{base_node}_{t_id}", 0), problem_state['task_time_window_lower'][t_id-1])
                if start_t <= problem_state['task_time_window_upper'][t_id-1]:
                    if problem_state['tugboat_horsepower'][k_id] >= problem_state['task_min_horsepower'][t_id-1]:
                        return AppendTaskOperator(tugboat_ids=k_id, task_id=t_id, start_time=start_t), algorithm_data

    return None, algorithm_data
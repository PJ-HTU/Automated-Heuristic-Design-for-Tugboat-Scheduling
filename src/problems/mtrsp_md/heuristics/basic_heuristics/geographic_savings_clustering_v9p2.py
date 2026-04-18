import math
from typing import List, Dict, Union, Tuple

def geographic_savings_clustering_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Hierarchical Geographic Clustering and Savings-based Heuristic.
    1. Clusters uncompleted tasks to their nearest base.
    2. Within each cluster, calculates 'savings' for potential task sequences.
    3. Attempts to insert the highest-saving pair into an available tugboat's route.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_bases = problem_state['tugboat_base_assignment']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Geographic Clustering (Task to Base)
    # Map task to its closest base (origin node)
    task_to_base = {}
    for t_id in uncompleted_tasks:
        best_base = -1
        min_dist = float('inf')
        for b in range(1, num_bases + 1):
            dist = time_matrix.get(f"-{b}_{t_id}", 999.0)
            if dist < min_dist:
                min_dist = dist
                best_base = -b
        task_to_base[t_id] = best_base

    # 3. Clarke-and-Wright Style Savings Calculation
    # Savings(i, j) = Time(Base, i) + Time(j, Base_End) - Time(i, j)
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            base_node = task_to_base[i]
            # Ensure they belong to the same cluster for this strategy
            if base_node != task_to_base[j]: continue
            
            base_idx = abs(base_node)
            end_node = num_tasks + base_idx
            
            t_bi = time_matrix.get(f"{base_node}_{i}", 999.0)
            t_je = time_matrix.get(f"{j}_{end_node}", 999.0)
            t_ij = time_matrix.get(f"{i}_{j}", 999.0)
            
            # Temporal compatibility check
            if problem_state['task_time_window_lower'][i-1] + problem_state['task_service_time'][i-1] + t_ij > problem_state['task_time_window_upper'][j-1]:
                continue
                
            s_val = t_bi + t_je - t_ij
            if s_val > 0:
                savings.append((s_val, i, j, base_node))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to implement the best saving
    for _, task_i, task_j, base_node in savings:
        # Find tugboats at this base
        eligible_tugs = [k for k, b in enumerate(tug_bases) if b == base_node]
        
        for tug_id in eligible_tugs:
            route = current_sol.routes[tug_id]
            
            # Strategy: If tug is idle, try to assign the sequence i -> j
            if len(route) == 0:
                # Check Horsepower for task_i
                if tug_hp[tug_id] >= task_min_hp[task_i-1]:
                    # Check Timing for task_i
                    arrival_i = time_matrix.get(f"{base_node}_{task_i}", 0)
                    start_i = max(arrival_i, problem_state['task_time_window_lower'][task_i-1])
                    
                    if start_i <= problem_state['task_time_window_upper'][task_i-1]:
                        # Valid for i, now check if j can follow
                        finish_i = start_i + problem_state['task_service_time'][task_i-1]
                        arrival_j = finish_i + time_matrix.get(f"{task_i}_{task_j}", 0)
                        start_j = max(arrival_j, problem_state['task_time_window_lower'][task_j-1])
                        
                        if start_j <= problem_state['task_time_window_upper'][task_j-1]:
                            # Success! Use AppendTaskOperator for the first task
                            return AppendTaskOperator(tugboat_ids=tug_id, task_id=task_i, start_time=start_i), algorithm_data

    # 5. Fallback: If no high-saving pairs work, pick the most urgent uncompleted task
    # and assign it to the nearest available tugboat
    uncompleted_tasks.sort(key=lambda x: problem_state['task_time_window_lower'][x-1])
    target_task = uncompleted_tasks[0]
    target_base = task_to_base[target_task]
    
    available_tugs = [k for k, b in enumerate(tug_bases) if b == target_base]
    for tug_id in available_tugs:
        # Simple check: can this tug handle the HP alone?
        if tug_hp[tug_id] >= task_min_hp[target_task-1]:
            route = current_sol.routes[tug_id]
            last_node = target_base if not route else route[-1]
            last_time = 0 if not route else current_sol.task_start_times[last_node] + problem_state['task_service_time'][last_node-1]
            
            travel_key = f"{last_node}_{target_task}"
            arrival_time = last_time + time_matrix.get(travel_key, 0)
            start_time = max(arrival_time, problem_state['task_time_window_lower'][target_task-1])
            
            if start_time <= problem_state['task_time_window_upper'][target_task-1]:
                return AppendTaskOperator(tugboat_ids=tug_id, task_id=target_task, start_time=start_time), algorithm_data

    return None, algorithm_data
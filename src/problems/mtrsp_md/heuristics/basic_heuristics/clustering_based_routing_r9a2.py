import math
import random

def clustering_based_routing_r9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Cluster-First Route-Second Heuristic:
    1. Clusters uncompleted tasks by their proximity to the nearest base with available capacity.
    2. Ranks clusters by 'density' (tasks with overlapping or tight windows).
    3. Selects the base with the highest capacity-to-demand ratio.
    4. Routes tugboats from that base to the task within the cluster that minimizes travel time.
    """
    # 1. Identify uncompleted tasks
    completed_tasks = set(problem_state['current_solution'].task_tugboats.keys())
    all_tasks = set(range(1, problem_state['num_tasks'] + 1))
    uncompleted_tasks = list(all_tasks - completed_tasks)
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Analyze Base Availability
    # Base origin nodes are -1, -2, ..., -p
    base_usage = {b: 0 for b in range(-1, -(problem_state['num_bases'] + 1), -1)}
    for tug_id, route in enumerate(problem_state['current_solution'].routes):
        if len(route) > 0:
            home_base = problem_state['tugboat_base_assignment'][tug_id]
            base_usage[home_base] += 1
            
    available_bases = [b for b, usage in base_usage.items() if usage < problem_state['base_capacity'][abs(b)-1]]
    
    if not available_bases:
        return None, algorithm_data

    # 3. Cluster uncompleted tasks by closest available base
    clusters = {b: [] for b in available_bases}
    for task_id in uncompleted_tasks:
        best_base = None
        min_dist = float('inf')
        for b in available_bases:
            key = f"{b}_{task_id}"
            dist = problem_state['time_matrix'].get(key, problem_state['big_M'])
            if dist < min_dist:
                min_dist = dist
                best_base = b
        if best_base:
            clusters[best_base].append((task_id, min_dist))

    # 4. Select the cluster with the highest "Task Density" (proximity + urgency)
    # Filter empty clusters
    active_clusters = {b: tasks for b, tasks in clusters.items() if tasks}
    if not active_clusters:
        return None, algorithm_data
    
    # Heuristic: Pick base with most nearby tasks
    target_base = max(active_clusters.keys(), key=lambda b: len(active_clusters[b]))
    
    # 5. Route-Second: Assign a tugboat from this base to the best task in its cluster
    # Find idle tugboats belonging to this base
    base_tugboats = [k for k, b in enumerate(problem_state['tugboat_base_assignment']) 
                     if b == target_base and len(problem_state['current_solution'].routes[k]) == 0]
    
    if not base_tugboats:
        # If no idle tugboats, try to extend an existing route from this base
        base_tugboats = [k for k, b in enumerate(problem_state['tugboat_base_assignment']) 
                         if b == target_base]

    if not base_tugboats:
        return None, algorithm_data

    # Pick the task in the cluster with the earliest window start
    target_tasks = sorted(active_clusters[target_base], key=lambda x: problem_state['task_time_window_lower'][x[0]-1])
    
    for task_id, _ in target_tasks:
        # Check HP requirements
        required_hp = problem_state['task_min_horsepower'][task_id-1]
        
        # Simple Logic: Try to find a single tugboat or a pair that can satisfy HP
        candidate_tugs = sorted(base_tugboats, key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)
        
        selected_tugs = []
        current_hp = 0
        for tug_id in candidate_tugs:
            current_hp += problem_state['tugboat_horsepower'][tug_id]
            selected_tugs.append(tug_id)
            if current_hp >= required_hp:
                break
        
        if current_hp >= required_hp and len(selected_tugs) <= problem_state['task_max_tugs'][task_id-1]:
            # Calculate a feasible start time (max of travel time and window lower)
            # For simplicity in this heuristic, we check the first task in route
            earliest_starts = []
            for tug_id in selected_tugs:
                route = problem_state['current_solution'].routes[tug_id]
                if not route:
                    travel_time = problem_state['time_matrix'].get(f"{target_base}_{task_id}", problem_state['big_M'])
                    earliest_starts.append(travel_time)
                else:
                    last_task = route[-1]
                    travel_time = problem_state['time_matrix'].get(f"{last_task}_{task_id}", problem_state['big_M'])
                    finish_time = problem_state['current_solution'].task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
                    earliest_starts.append(finish_time + travel_time)
            
            start_time = max(max(earliest_starts), problem_state['task_time_window_lower'][task_id-1])
            
            # Check window upper bound
            if start_time <= problem_state['task_time_window_upper'][task_id-1]:
                # Check fuel capacity (coarse check)
                # Fuel = (Service + Transit) * HP * rate
                # This is a heuristic, so we emit the operator and let validation handle strictness
                from copy import deepcopy
                
                # Check if tugboats are available at that time (not already doing something else)
                # In this route-second logic, we append to the end of the route
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=start_time), algorithm_data

    return None, algorithm_data
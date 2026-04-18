import math

def clarke_wright_savings_multi_base_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Clarke-Wright Savings-based heuristic adapted for Multi-Base 
    and collaborative tugboat requirements.
    """
    # 1. Extract problem parameters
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
    service_times = problem_state['task_service_time']
    current_sol = problem_state['current_solution']

    # Initialize algorithm data if not present
    if 'initialized' not in algorithm_data:
        algorithm_data['initialized'] = True
        algorithm_data['processed_tasks'] = set()

    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix for each tugboat (since bases differ)
    # Saving(i, j, k) = Time(Base_k, i) + Time(j, End_k) - Time(i_exit, j_entry)
    savings = []
    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        origin_node = str(base_id)
        dest_node = str(num_tasks - base_id)
        
        for i in unserved_tasks:
            for j in unserved_tasks:
                if i == j: continue
                
                key_base_i = f"{origin_node}_{i}"
                key_j_dest = f"{j}_{dest_node}"
                key_i_j = f"{i}_{j}"
                
                if all(key in time_matrix for key in [key_base_i, key_j_dest, key_i_j]):
                    s_val = time_matrix[key_base_i] + time_matrix[key_j_dest] - time_matrix[key_i_j]
                    if s_val > 0:
                        savings.append((s_val, k, i, j))

    # Sort savings in descending order
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to apply the best feasible saving
    for s_val, k, i, j in savings:
        # Check if tugboat k can handle task i then task j
        route_k = current_sol.routes[k]
        
        # Simple Logic: If tugboat k is empty, it can start a route with i or j
        # If it already has tasks, we check if we can append
        if len(route_k) == 0:
            # Try to serve task i first
            start_time_i = max(tw_lower[i-1], time_matrix.get(f"{tug_base_map[k]}_{i}", 0))
            if start_time_i <= tw_upper[i-1]:
                # Check collaborative requirements
                current_hp = tug_hp[k]
                if current_hp >= task_min_hp[i-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=i, start_time=start_time_i), algorithm_data
                else:
                    # Task i needs more tugboats - find a partner
                    partners = []
                    sum_hp = current_hp
                    for other_k in range(num_tugboats):
                        if other_k == k: continue
                        if len(current_sol.routes[other_k]) == 0:
                            partners.append(other_k)
                            sum_hp += tug_hp[other_k]
                            if sum_hp >= task_min_hp[i-1] and (len(partners) + 1) <= task_max_tugs[i-1]:
                                return AppendTaskOperator(tugboat_ids=[k] + partners, task_id=i, start_time=start_time_i), algorithm_data
        
        elif route_k[-1] == i:
            # Check if we can append j after i in route k
            prev_task = i
            prev_start = current_sol.task_start_times.get(i, tw_lower[i-1])
            travel_time = time_matrix.get(f"{prev_task}_{j}", 999)
            arrival_j = prev_start + service_times[prev_task-1] + travel_time
            start_time_j = max(arrival_j, tw_lower[j-1])
            
            if start_time_j <= tw_upper[j-1]:
                # Check fuel and HP
                if tug_hp[k] >= task_min_hp[j-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=j, start_time=start_time_j), algorithm_data

    # 5. Fallback: If no high-saving pairs work, try to serve the earliest unserved task
    unserved_tasks.sort(key=lambda x: tw_lower[x-1])
    target_task = unserved_tasks[0]
    
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) == 0:
            start_node = tug_base_map[k]
            travel_time = time_matrix.get(f"{start_node}_{target_task}", 999)
            start_time = max(tw_lower[target_task-1], travel_time)
            if start_time <= tw_upper[target_task-1]:
                # Check HP requirement for single tugboat
                if tug_hp[k] >= task_min_hp[target_task-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=target_task, start_time=start_time), algorithm_data

    return None, algorithm_data
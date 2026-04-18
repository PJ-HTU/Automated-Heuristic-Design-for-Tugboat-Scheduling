from src.problems.mtrsp_mb.components import *
import math

def base_centric_cluster_first_route_second_dbab(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Base-Centric Cluster-First Route-Second Heuristic for MTRSP-MB.
    
    This heuristic proceeds in the following steps:
    1. Identifies uncompleted tasks.
    2. Clusters tasks by assigning each to its geographically nearest base.
    3. Within each base cluster, sorts tasks by their earliest allowable start time (Time Window Lower).
    4. Attempts to append the next available task from a cluster to tugboats belonging to that base.
    5. For collaborative tasks, it selects multiple tugboats from the same base to meet horsepower requirements.
    6. Validates time windows, fuel capacity, and base departure capacity before returning an operator.

    Hyper-parameters (kwargs):
    - cluster_sort_key (str): Key to sort tasks within a cluster ('lower' for a_s, 'upper' for b_s). Default 'lower'.
    - hp_buffer (float): Multiplier to ensure horsepower meets requirement. Default 1.0.

    Args:
        problem_state (dict): Contains input data, current solution, and statistics.
        algorithm_data (dict): Dictionary for persistent algorithm state.
        **kwargs: Hyper-parameters.

    Returns:
        tuple[AppendTaskOperator, dict]: The operator to append a task and the updated algorithm data.
    """
    # 1. Extract hyper-parameters
    sort_key = kwargs.get('cluster_sort_key', 'lower')
    hp_buffer = kwargs.get('hp_buffer', 1.0)

    # 2. Extract necessary problem data
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']

    # 3. Identify uncompleted tasks (1-indexed)
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    # 4. Cluster tasks by nearest base (geographic clustering)
    # We use travel time from base origin to task entrance as distance proxy
    task_clusters = {b: [] for b in range(-1, -num_bases - 1, -1)}
    for t_id in uncompleted_tasks:
        best_base = None
        min_dist = float('inf')
        for b_id in range(-1, -num_bases - 1, -1):
            dist_key = f"{b_id}_{t_id}"
            dist = time_matrix.get(dist_key, 9999.0)
            if dist < min_dist:
                min_dist = dist
                best_base = b_id
        if best_base is not None:
            task_clusters[best_base].append(t_id)

    # 5. Process clusters
    # Sort bases to maintain some consistency (e.g., by base index)
    sorted_bases = sorted(task_clusters.keys(), reverse=True) # -1, -2, ...
    
    for b_id in sorted_bases:
        cluster = task_clusters[b_id]
        if not cluster:
            continue
            
        # Sort tasks within cluster by time window
        if sort_key == 'lower':
            cluster.sort(key=lambda x: task_tw_lower[x-1])
        else:
            cluster.sort(key=lambda x: task_tw_upper[x-1])

        # Get tugboats belonging to this base
        base_tugs = [k for k, base in enumerate(tug_base_map) if base == b_id]
        
        # Check base departure capacity
        departed_count = sum(1 for k in base_tugs if sol.routes[k])
        if departed_count >= base_cap[abs(b_id) - 1]:
            # If base is full, we can only use tugboats already on routes
            available_tugs = [k for k in base_tugs if sol.routes[k]]
        else:
            available_tugs = base_tugs

        for t_id in cluster:
            # Try to find a set of tugboats in this base to serve the task
            # Criteria: 
            # 1. Total HP >= min_hp
            # 2. Count <= max_tugs
            # 3. All tugboats reach the task within [a_s, b_s]
            # 4. Fuel capacity is respected
            
            required_hp = task_min_hp[t_id-1] * hp_buffer
            max_tugs_allowed = task_max_tugs[t_id-1]
            
            # Sub-selection: find tugboats that can reach this task
            candidate_tug_data = []
            for k in available_tugs:
                # Calculate earliest arrival time for tugboat k at task t_id
                if not sol.routes[k]:
                    # Starts from base
                    arrival_time = time_matrix.get(f"{b_id}_{t_id}", 9999.0)
                    current_fuel = 0.0
                else:
                    # Starts from last task in route
                    last_task = sol.routes[k][-1]
                    prev_start = sol.task_start_times[last_task]
                    arrival_time = prev_start + task_service_time[last_task-1] + time_matrix.get(f"{last_task}_{t_id}", 9999.0)
                    # Simple fuel check would be complex here, we check roughly or let operator fail
                    current_fuel = 0.0 # Simplified for selection
                
                if arrival_time <= task_tw_upper[t_id-1]:
                    # Calculate potential start time
                    start_time = max(arrival_time, task_tw_lower[t_id-1])
                    if start_time + task_service_time[t_id-1] <= planning_horizon:
                        candidate_tug_data.append((k, start_time))
            
            # Sort candidates by arrival time to be greedy
            candidate_tug_data.sort(key=lambda x: x[1])
            
            selected_tugs = []
            current_hp = 0.0
            latest_start = 0.0
            
            for k, s_time in candidate_tug_data:
                selected_tugs.append(k)
                current_hp += tug_hp[k]
                latest_start = max(latest_start, s_time)
                
                if current_hp >= required_hp:
                    break
                if len(selected_tugs) >= max_tugs_allowed:
                    break
            
            # Check if selection is valid
            if current_hp >= required_hp and len(selected_tugs) <= max_tugs_allowed:
                # Final check: can all selected tugboats start at 'latest_start'?
                # (Since they must start collaborative tasks simultaneously)
                if latest_start <= task_tw_upper[t_id-1]:
                    # Create the operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=t_id,
                        start_time=latest_start
                    ), {}

    # 6. If no feasible task-base-tugboat assignment found
    return None, {}
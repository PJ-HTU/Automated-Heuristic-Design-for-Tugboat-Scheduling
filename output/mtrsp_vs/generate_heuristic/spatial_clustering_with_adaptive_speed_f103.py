from src.problems.mtrsp_vs.components import *
from typing import Union

def spatial_clustering_with_adaptive_speed_f103(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator, None], dict]:
    """Spatial Clustering with Adaptive Speed heuristic for MTRSP-VS.
    
    This heuristic builds a solution by clustering tasks spatially and assigning them to tugboats.
    Uses adaptive speed selection based on transit distance.

    Args:
        problem_state (dict): Problem state containing all necessary data
        algorithm_data (dict): Algorithm state for tracking clustering progress
        **kwargs: Hyper-parameters including num_clusters, long_transit_threshold, short_transit_threshold, service_speed_level, fuel_safety_margin

    Returns:
        AppendTaskOperator or None: Operator to add next task, or None if complete
        dict: Updated algorithm_data
    """
    # Extract hyper-parameters with defaults
    num_clusters = kwargs.get('num_clusters', None)
    long_transit_threshold = kwargs.get('long_transit_threshold', 1.5)
    short_transit_threshold = kwargs.get('short_transit_threshold', 0.5)
    service_speed_level = kwargs.get('service_speed_level', 1)
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.9)
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    avg_transit_distance = problem_state['avg_transit_distance']
    current_solution = problem_state['current_solution']
    get_problem_state = problem_state['get_problem_state']
    
    if num_clusters is None:
        num_clusters = num_tugboats
    
    # Initialize clustering on first call
    if not algorithm_data.get('initialized', False):
        clusters = _create_spatial_clusters(num_tasks, num_clusters, problem_state['distance_matrix'])
        cluster_task_order = {}
        for cluster_idx, task_list in enumerate(clusters):
            if len(task_list) > 0:
                sorted_tasks = sorted(task_list, key=lambda t: problem_state['task_time_window_upper'][t - 1])
                cluster_task_order[cluster_idx] = sorted_tasks
            else:
                cluster_task_order[cluster_idx] = []
        cluster_assignments = {tugboat_id: tugboat_id % num_clusters for tugboat_id in range(num_tugboats)}
        next_task_index = {tugboat_id: 0 for tugboat_id in range(num_tugboats)}
        algorithm_data = {'clusters': clusters, 'cluster_assignments': cluster_assignments, 'cluster_task_order': cluster_task_order, 'next_task_index': next_task_index, 'initialized': True}
    
    clusters = algorithm_data['clusters']
    cluster_assignments = algorithm_data['cluster_assignments']
    cluster_task_order = algorithm_data['cluster_task_order']
    next_task_index = algorithm_data['next_task_index']
    completed_tasks = set(current_solution.task_tugboats.keys())
    
    best_operator = None
    best_tugboat_id = None
    
    for tugboat_id in range(num_tugboats):
        cluster_idx = cluster_assignments[tugboat_id]
        task_idx = next_task_index[tugboat_id]
        tasks_in_cluster = cluster_task_order.get(cluster_idx, [])
        while task_idx < len(tasks_in_cluster):
            task_id = tasks_in_cluster[task_idx]
            if task_id not in completed_tasks:
                operator = _try_assign_task(task_id, tugboat_id, current_solution, problem_state, service_speed_level, long_transit_threshold, short_transit_threshold, fuel_safety_margin)
                if operator is not None:
                    best_operator = operator
                    best_tugboat_id = tugboat_id
                    break
            task_idx += 1
        if best_operator is not None:
            break
    
    if best_operator is not None and best_tugboat_id is not None:
        new_algorithm_data = algorithm_data.copy()
        new_next_task_index = next_task_index.copy()
        new_next_task_index[best_tugboat_id] = next_task_index[best_tugboat_id] + 1
        new_algorithm_data['next_task_index'] = new_next_task_index
        return best_operator, new_algorithm_data
    
    return None, {}


def _create_spatial_clusters(num_tasks, num_clusters, distance_matrix):
    """Create spatial clusters of tasks based on entrance location proximity."""
    if num_tasks == 0 or num_clusters <= 0:
        return [[] for _ in range(max(1, num_clusters))]
    depot_distances = []
    for task_id in range(1, num_tasks + 1):
        key = f'0_{task_id}'
        dist = distance_matrix.get(key, 0.0)
        depot_distances.append((task_id, dist))
    depot_distances.sort(key=lambda x: x[1])
    clusters = [[] for _ in range(num_clusters)]
    for i, (task_id, dist) in enumerate(depot_distances):
        cluster_idx = i % num_clusters
        clusters[cluster_idx].append(task_id)
    return clusters


def _try_assign_task(task_id, tugboat_id, current_solution, problem_state, service_speed_level, long_transit_threshold, short_transit_threshold, fuel_safety_margin):
    """Try to assign a task to a tugboat, returning an operator if feasible."""
    num_tasks = problem_state['num_tasks']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_distance = problem_state['task_service_distance']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    speed_values = problem_state['speed_values']
    speed_power_coefficients = problem_state['speed_power_coefficients']
    distance_matrix = problem_state['distance_matrix']
    planning_horizon = problem_state['planning_horizon']
    avg_transit_distance = problem_state['avg_transit_distance']
    
    if tugboat_horsepower[tugboat_id] < task_min_horsepower[task_id - 1]:
        return None
    
    route = current_solution.routes[tugboat_id]
    if len(route) == 0:
        from_node = -1
        current_time = 0.0
        fuel_used = 0.0
    else:
        from_node = route[-1]
        if from_node in current_solution.task_start_times:
            service_speed = current_solution.task_service_speeds.get(from_node, service_speed_level)
            service_time = task_service_distance[from_node - 1] / speed_values[service_speed]
            current_time = current_solution.task_start_times[from_node] + service_time
        else:
            current_time = 0.0
        fuel_used = _calculate_tugboat_fuel(tugboat_id, current_solution, problem_state)
    
    if from_node == -1:
        transit_key = f'0_{task_id}'
    else:
        transit_key = f'{from_node}_{task_id}'
    transit_distance = distance_matrix.get(transit_key, 0.0)
    
    if transit_distance > long_transit_threshold * avg_transit_distance:
        transit_speed = 2
    elif transit_distance < short_transit_threshold * avg_transit_distance:
        transit_speed = 0
    else:
        transit_speed = 1
    
    transit_time = transit_distance / speed_values[transit_speed]
    arrival_time = current_time + transit_time
    start_time = max(arrival_time, task_time_window_lower[task_id - 1])
    
    if start_time > task_time_window_upper[task_id - 1]:
        return None
    
    service_time = task_service_distance[task_id - 1] / speed_values[service_speed_level]
    completion_time = start_time + service_time
    if completion_time > planning_horizon:
        return None
    
    transit_fuel = tugboat_beta[tugboat_id] * speed_power_coefficients[transit_speed] * tugboat_horsepower[tugboat_id] * transit_time
    service_fuel = tugboat_alpha[tugboat_id] * speed_power_coefficients[service_speed_level] * tugboat_horsepower[tugboat_id] * service_time
    total_fuel = fuel_used + transit_fuel + service_fuel
    
    return_key = f'{task_id}_{num_tasks + 1}'
    return_distance = distance_matrix.get(return_key, 0.0)
    return_time = return_distance / speed_values[1]
    return_fuel = tugboat_beta[tugboat_id] * speed_power_coefficients[1] * tugboat_horsepower[tugboat_id] * return_time
    
    if total_fuel + return_fuel > tugboat_fuel_capacity[tugboat_id] * fuel_safety_margin:
        return None
    
    return AppendTaskOperator(tugboat_ids=tugboat_id, task_id=task_id, start_time=start_time, service_speed=service_speed_level, transit_speeds_to=transit_speed, transit_speeds_from=1)


def _calculate_tugboat_fuel(tugboat_id, solution, problem_state):
    """Calculate current fuel consumption for a tugboat."""
    route = solution.routes[tugboat_id]
    if len(route) == 0:
        return 0.0
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    speed_power_coefficients = problem_state['speed_power_coefficients']
    task_service_distance = problem_state['task_service_distance']
    total_fuel = 0.0
    for task_id in route:
        if task_id in solution.task_service_speeds:
            service_speed = solution.task_service_speeds[task_id]
            service_time = task_service_distance[task_id - 1] / speed_values[service_speed]
            service_fuel = tugboat_alpha[tugboat_id] * speed_power_coefficients[service_speed] * tugboat_horsepower[tugboat_id] * service_time
            total_fuel += service_fuel
    for arc_key, transit_speed in solution.transit_speeds.items():
        tug_id, from_node, to_node = arc_key
        if tug_id == tugboat_id:
            distance_matrix = problem_state['distance_matrix']
            if from_node == -1:
                dist_key = f'0_{to_node}'
            elif to_node == problem_state['num_tasks']:
                dist_key = f'{from_node}_{problem_state["num_tasks"] + 1}'
            else:
                dist_key = f'{from_node}_{to_node}'
            transit_distance = distance_matrix.get(dist_key, 0.0)
            transit_time = transit_distance / speed_values[transit_speed]
            transit_fuel = tugboat_beta[tugboat_id] * speed_power_coefficients[transit_speed] * tugboat_horsepower[tugboat_id] * transit_time
            total_fuel += transit_fuel
    return total_fuel
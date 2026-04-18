from src.problems.mtrsp_vs.components import *
import copy

def distance_priority_heuristic_5762(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    DistancePriorityHeuristic: This constructive heuristic orders unassigned tasks by their service distance (task_service_distance) in ascending order.
    It assigns closer tasks first to minimize transit time, using AppendTaskOperator with fast transit speeds to reach them quickly but medium service speeds, and tracks assigned distances in algorithm_data.

    This heuristic builds solutions constructively by selecting the unassigned task with the smallest service distance and appending it to the most suitable tugboat (based on minimal transit distance from the tugboat's current position).
    It ensures feasibility by checking horsepower requirements (single tugboat assignment), time windows, planning horizon, and fuel capacity constraints.
    If no feasible assignment is found for the selected task, it returns None (no operator). If no unassigned tasks remain, it also returns None.

    Hyper-parameters in kwargs:
    - service_speed_level (int, default 1): Speed level index for service operations (0=slow, 1=medium, 2=fast). Defaults to 1 (medium) as per heuristic description.
    - transit_speed_level (int, default 2): Speed level index for transit operations (0=slow, 1=medium, 2=fast). Defaults to 2 (fast) as per heuristic description.

    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks.
            - num_tugboats (int): Total number of tugboats.
            - task_max_tugs (list[int]): Maximum tugboats per task.
            - task_min_horsepower (list[float]): Minimum horsepower per task.
            - task_time_window_lower (list[float]): Earliest start times.
            - task_time_window_upper (list[float]): Latest start times.
            - task_service_distance (list[float]): Service distances.
            - tugboat_horsepower (list[float]): Tugboat horsepowers.
            - tugboat_fuel_capacity (list[float]): Tugboat fuel capacities.
            - tugboat_alpha (list[float]): Service fuel coefficients.
            - tugboat_beta (list[float]): Transit fuel coefficients.
            - speed_values (list[float]): Speed values for levels.
            - speed_power_coefficients (list[float]): Power coefficients.
            - distance_matrix (dict[str, float]): Distance matrix.
            - planning_horizon (float): Max planning time.
            - current_solution (Solution): Current solution instance.
        algorithm_data (dict): The algorithm dictionary for current algorithm only. In this algorithm, the following items are necessary:
            - assigned_distances (list[float], optional): List of service distances of previously assigned tasks. Defaults to empty list if not present.

    Returns:
        AppendTaskOperator: The operator to append the selected task to the chosen tugboat with specified speeds and start time, or None if no feasible assignment found.
        dict: Updated algorithm_data with 'assigned_distances' appended with the service distance of the newly assigned task, or unchanged if no assignment.
    """
    # Extract hyper-parameters with defaults
    service_speed_level = kwargs.get('service_speed_level', 1)
    transit_speed_level = kwargs.get('transit_speed_level', 2)
    
    # Extract necessary data from problem_state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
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
    current_solution = problem_state['current_solution']
    
    # Get unassigned tasks: tasks not in task_tugboats
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [s for s in range(1, num_tasks + 1) if s not in assigned_tasks]
    
    # If no unassigned tasks, return None
    if not unassigned_tasks:
        return None, {}
    
    # Sort unassigned tasks by service distance ascending
    unassigned_tasks.sort(key=lambda s: task_service_distance[s-1])
    
    # Pick the first task (smallest service distance)
    selected_task = unassigned_tasks[0]
    
    # Now, find the best tugboat: one that can feasibly append this task, prioritizing minimal transit distance
    best_tugboat = None
    best_transit_dist = float('inf')
    best_start_time = None
    
    for k in range(num_tugboats):
        # Check basic feasibility for single tugboat assignment
        if task_max_tugs[selected_task-1] < 1 or tugboat_horsepower[k] < task_min_horsepower[selected_task-1]:
            continue
        
        # Determine current position and time for tugboat k
        route = current_solution.routes[k]
        if not route:
            current_node = 0
            current_time = 0.0
        else:
            last_task = route[-1]
            current_node = last_task
            last_start = current_solution.task_start_times[last_task]
            last_service_speed = current_solution.task_service_speeds[last_task]
            last_service_time = task_service_distance[last_task-1] / speed_values[last_service_speed]
            current_time = last_start + last_service_time
        
        # Calculate transit distance and time to selected_task start
        transit_key = f'{current_node}_{selected_task}'
        if transit_key not in distance_matrix:
            continue
        transit_dist = distance_matrix[transit_key]
        transit_time = transit_dist / speed_values[transit_speed_level]
        arrival_time = current_time + transit_time
        
        # Calculate proposed start time
        proposed_start_time = max(task_time_window_lower[selected_task-1], arrival_time)
        service_time = task_service_distance[selected_task-1] / speed_values[service_speed_level]
        completion_time = proposed_start_time + service_time
        
        # Check time feasibility
        if proposed_start_time > task_time_window_upper[selected_task-1] or completion_time > planning_horizon:
            continue
        
        # Calculate current fuel used by tugboat k
        fuel_used = 0.0
        if route:
            prev_node = 0
            for task in route:
                # Transit fuel
                t_key = f'{prev_node}_{task}'
                if t_key in distance_matrix:
                    t_dist = distance_matrix[t_key]
                    t_speed = current_solution.transit_speeds[(k, prev_node, task)]
                    t_time = t_dist / speed_values[t_speed]
                    fuel_transit = tugboat_beta[k] * tugboat_horsepower[k] * speed_power_coefficients[t_speed] * t_time
                    fuel_used += fuel_transit
                # Service fuel
                s_speed = current_solution.task_service_speeds[task]
                s_time = task_service_distance[task-1] / speed_values[s_speed]
                fuel_service = tugboat_alpha[k] * tugboat_horsepower[k] * speed_power_coefficients[s_speed] * s_time
                fuel_used += fuel_service
                prev_node = task
            # Transit back to depot
            depot_key = f'{prev_node}_{num_tasks+1}'
            if depot_key in distance_matrix:
                d_dist = distance_matrix[depot_key]
                d_speed = current_solution.transit_speeds[(k, prev_node, num_tasks+1)]
                d_time = d_dist / speed_values[d_speed]
                fuel_depot = tugboat_beta[k] * tugboat_horsepower[k] * speed_power_coefficients[d_speed] * d_time
                fuel_used += fuel_depot
        
        # Calculate fuel for new operation
        new_transit_fuel = tugboat_beta[k] * tugboat_horsepower[k] * speed_power_coefficients[transit_speed_level] * transit_time
        new_service_fuel = tugboat_alpha[k] * tugboat_horsepower[k] * speed_power_coefficients[service_speed_level] * service_time
        total_new_fuel = new_transit_fuel + new_service_fuel
        
        # Check fuel feasibility
        if fuel_used + total_new_fuel > tugboat_fuel_capacity[k]:
            continue
        
        # Update best if this has smaller transit distance
        if transit_dist < best_transit_dist:
            best_transit_dist = transit_dist
            best_tugboat = k
            best_start_time = proposed_start_time
    
    # If no feasible tugboat found, return None
    if best_tugboat is None:
        return None, {}
    
    # Create the operator
    operator = AppendTaskOperator(
        tugboat_ids=best_tugboat,
        task_id=selected_task,
        start_time=best_start_time,
        service_speed=service_speed_level,
        transit_speeds_to=transit_speed_level,
        transit_speeds_from=transit_speed_level  # Since it's append, transit from task to depot if last
    )
    
    # Update algorithm_data
    updated_algorithm_data = copy.deepcopy(algorithm_data)
    if 'assigned_distances' not in updated_algorithm_data:
        updated_algorithm_data['assigned_distances'] = []
    updated_algorithm_data['assigned_distances'].append(task_service_distance[selected_task-1])
    
    return operator, updated_algorithm_data
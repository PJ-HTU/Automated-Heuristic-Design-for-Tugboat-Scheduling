from src.problems.mtrsp_vs.components import AppendTaskOperator
import copy

def fuel_efficient_heuristic_2d3f(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    FuelEfficientHeuristic: This constructive heuristic prioritizes unassigned tasks based on a fuel efficiency score calculated as the minimum possible fuel consumption using slow speed (index 0) and a single tugboat that meets the horsepower requirement. It selects the most efficient task each step, appends it to the tugboat with sufficient remaining fuel using AppendTaskOperator with slow speeds for both service and transit, and updates algorithm_data with cumulative fuel tracking per tugboat.

    Hyper-parameters in kwargs:
    - speed_level (int): The speed level index to use for service and transit (default: 0 for slow speed). This ensures fuel efficiency by using the slowest speed.

    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks.
            - num_tugboats (int): Total number of tugboats.
            - task_min_horsepower (list[float]): Minimum horsepower required for each task.
            - task_time_window_lower (list[float]): Earliest start time for each task.
            - task_time_window_upper (list[float]): Latest start time for each task.
            - task_service_distance (list[float]): Service distance for each task.
            - tugboat_horsepower (list[float]): Horsepower of each tugboat.
            - tugboat_fuel_capacity (list[float]): Fuel capacity of each tugboat.
            - tugboat_alpha (list[float]): Service fuel consumption coefficient for each tugboat.
            - tugboat_beta (list[float]): Transit fuel consumption coefficient for each tugboat.
            - speed_values (list[float]): Speed values for speed levels.
            - speed_power_coefficients (list[float]): Power coefficients for speed levels.
            - distance_matrix (dict[str, float]): Distance matrix.
            - planning_horizon (float): Total planning horizon.
            - current_solution (Solution): Current solution instance.
        algorithm_data (dict): The algorithm dictionary for current algorithm only. In this algorithm, the following items are necessary:
            - cumulative_fuel (list[float]): Cumulative fuel used by each tugboat (length num_tugboats). If not present, initialized to [0.0] * num_tugboats.

    Returns:
        AppendTaskOperator: The operator to append the selected task to a suitable tugboat with slow speeds, or None if no feasible task-tugboat pair is found.
        dict: Updated algorithm_data with 'cumulative_fuel' reflecting the new fuel consumption for the assigned tugboat, or empty dict if no operator.

    Algorithm workflow:
    1. If algorithm_data lacks 'cumulative_fuel', initialize it to [0.0] * num_tugboats.
    2. Identify unassigned tasks (not in current_solution.task_tugboats).
    3. For each unassigned task s (1-indexed), compute T_s = task_service_distance[s-1] / speed_values[speed_level].
    4. Skip s if task_time_window_lower[s-1] + T_s > task_time_window_upper[s-1] or > planning_horizon.
    5. Find possible tugboats k (0-indexed) where tugboat_horsepower[k] >= task_min_horsepower[s-1].
    6. If no possible k, skip s.
    7. Compute fuel efficiency score for s as min over possible k of tugboat_alpha[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * T_s.
    8. Collect candidates as list of (s, score).
    9. If no candidates, return None, {}.
    10. Sort candidates by score ascending, select the best s.
    11. For the best s, iterate over possible k sorted by remaining fuel descending (tugboat_fuel_capacity[k] - cumulative_fuel[k]).
    12. For each k, compute transit distance to s: if current_solution.routes[k] empty, dist = distance_matrix.get(f'0_{s}', 0), else dist = distance_matrix.get(f'{current_solution.routes[k][-1]}_{s}', 0).
    13. Compute transit_time = dist / speed_values[speed_level], transit_fuel = tugboat_beta[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * transit_time.
    14. Compute service_fuel = tugboat_alpha[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * T_s.
    15. Compute transit_from_dist = distance_matrix.get(f'{s}_{num_tasks+1}', 0), transit_from_time = transit_from_dist / speed_values[speed_level], transit_from_fuel = tugboat_beta[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * transit_from_time.
    16. Compute total_fuel = service_fuel + transit_fuel + transit_from_fuel.
    17. If tugboat_fuel_capacity[k] - cumulative_fuel[k] < total_fuel, skip k.
    18. Compute arrival_time: if routes[k] empty, 0, else task_start_times[current_solution.routes[k][-1]] + (task_service_distance[current_solution.routes[k][-1]-1] / speed_values[current_solution.task_service_speeds[current_solution.routes[k][-1]]]) + transit_time.
    19. Compute start_time = max(task_time_window_lower[s-1], arrival_time).
    20. If start_time + T_s > task_time_window_upper[s-1] or > planning_horizon, skip k.
    21. If found such k, create AppendTaskOperator with tugboat_ids=k, task_id=s, start_time=start_time, service_speed=speed_level, transit_speeds_to=speed_level, transit_speeds_from=speed_level.
    22. Update cumulative_fuel[k] += total_fuel, return operator, {'cumulative_fuel': cumulative_fuel}.
    23. If no k for the best s, return None, {}.
    
    The algorithm returns None, {} if no unassigned tasks, no feasible candidates, or no suitable tugboat for the best task, ensuring it doesn't force invalid assignments.
    """
    # Extract hyper-parameters with defaults
    speed_level = kwargs.get('speed_level', 0)  # Default to slow speed (0)
    
    # Extract necessary problem_state items
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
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
    
    # Initialize cumulative_fuel if not in algorithm_data
    if 'cumulative_fuel' not in algorithm_data:
        cumulative_fuel = [0.0] * num_tugboats
    else:
        cumulative_fuel = copy.deepcopy(algorithm_data['cumulative_fuel'])
    
    # Identify unassigned tasks
    unassigned = [s for s in range(1, num_tasks + 1) if s not in current_solution.task_tugboats]
    if not unassigned:
        return None, {}
    
    # Collect candidates
    candidates = []
    for s in unassigned:
        T_s = task_service_distance[s - 1] / speed_values[speed_level]
        if task_time_window_lower[s - 1] + T_s > task_time_window_upper[s - 1] or task_time_window_lower[s - 1] + T_s > planning_horizon:
            continue
        possible_k = [k for k in range(num_tugboats) if tugboat_horsepower[k] >= task_min_horsepower[s - 1]]
        if not possible_k:
            continue
        scores = [tugboat_alpha[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * T_s for k in possible_k]
        min_score = min(scores) if scores else float('inf')
        candidates.append((s, min_score))
    
    if not candidates:
        return None, {}
    
    # Sort by score ascending, select best s
    candidates.sort(key=lambda x: x[1])
    best_s = candidates[0][0]
    
    # For best_s, find suitable k
    possible_k = [k for k in range(num_tugboats) if tugboat_horsepower[k] >= task_min_horsepower[best_s - 1]]
    # Sort by remaining fuel descending
    possible_k.sort(key=lambda k: tugboat_fuel_capacity[k] - cumulative_fuel[k], reverse=True)
    
    T_s = task_service_distance[best_s - 1] / speed_values[speed_level]
    for k in possible_k:
        # Compute transit to s
        if not current_solution.routes[k]:
            transit_dist = distance_matrix.get(f'0_{best_s}', 0)
        else:
            transit_dist = distance_matrix.get(f'{current_solution.routes[k][-1]}_{best_s}', 0)
        transit_time = transit_dist / speed_values[speed_level]
        transit_fuel = tugboat_beta[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * transit_time
        
        # Compute service fuel
        service_fuel = tugboat_alpha[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * T_s
        
        # Compute transit from s to depot
        transit_from_dist = distance_matrix.get(f'{best_s}_{num_tasks + 1}', 0)
        transit_from_time = transit_from_dist / speed_values[speed_level]
        transit_from_fuel = tugboat_beta[k] * speed_power_coefficients[speed_level] * tugboat_horsepower[k] * transit_from_time
        
        total_fuel = service_fuel + transit_fuel + transit_from_fuel
        remaining = tugboat_fuel_capacity[k] - cumulative_fuel[k]
        if remaining < total_fuel:
            continue
        
        # Compute start_time
        if not current_solution.routes[k]:
            arrival_time = 0
        else:
            last_task = current_solution.routes[k][-1]
            start_last = current_solution.task_start_times[last_task]
            T_last = task_service_distance[last_task - 1] / speed_values[current_solution.task_service_speeds[last_task]]
            arrival_time = start_last + T_last + transit_time
        start_time = max(task_time_window_lower[best_s - 1], arrival_time)
        if start_time + T_s > task_time_window_upper[best_s - 1] or start_time + T_s > planning_horizon:
            continue
        
        # Create operator
        operator = AppendTaskOperator(
            tugboat_ids=k,
            task_id=best_s,
            start_time=start_time,
            service_speed=speed_level,
            transit_speeds_to=speed_level,
            transit_speeds_from=speed_level
        )
        # Update cumulative_fuel
        new_cumulative_fuel = copy.deepcopy(cumulative_fuel)
        new_cumulative_fuel[k] += total_fuel
        return operator, {'cumulative_fuel': new_cumulative_fuel}
    
    # No suitable k
    return None, {}
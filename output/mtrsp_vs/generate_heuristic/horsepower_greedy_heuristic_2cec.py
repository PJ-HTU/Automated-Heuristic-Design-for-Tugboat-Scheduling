from src.problems.mtrsp_vs.components import *

def horsepower_greedy_heuristic_2cec(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    This heuristic implements a constructive approach for the MTRSP-VS problem, prioritizing tasks by their minimum horsepower requirements in ascending order.
    It selects the next unassigned task with the lowest horsepower need and assigns it to the fewest possible tugboats that collectively meet the horsepower requirement,
    while ensuring fuel capacity, time window, and planning horizon constraints are satisfied using medium speeds for both service and transit.
    The algorithm maintains feasibility by calculating arrival times, fuel consumption, and start times for collaborative assignments.
    It uses AppendTaskOperator to add the task to the selected tugboats' routes.

    Hyper-parameters in kwargs:
    - speed_level (int): The speed level index to use for service and transit (0=slow, 1=medium, 2=fast). Default is 1 (medium).

    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - current_solution (Solution): The current partial solution to extend.
            - num_tasks (int): Total number of tasks.
            - num_tugboats (int): Total number of tugboats.
            - task_min_horsepower (list[float]): Minimum horsepower requirements for tasks (length num_tasks).
            - task_max_tugs (list[int]): Maximum number of tugboats per task (length num_tasks).
            - task_time_window_lower (list[float]): Earliest start times for tasks (length num_tasks).
            - task_time_window_upper (list[float]): Latest start times for tasks (length num_tasks).
            - task_service_distance (list[float]): Service distances for tasks (length num_tasks).
            - tugboat_horsepower (list[float]): Horsepower of tugboats (length num_tugboats).
            - tugboat_fuel_capacity (list[float]): Fuel capacities of tugboats (length num_tugboats).
            - tugboat_alpha (list[float]): Service fuel coefficients (length num_tugboats).
            - tugboat_beta (list[float]): Transit fuel coefficients (length num_tugboats).
            - speed_values (list[float]): Speed values for levels (length 3).
            - distance_matrix (dict[str, float]): Distances between nodes.
            - planning_horizon (float): Maximum time horizon.
        algorithm_data (dict): The algorithm dictionary for current algorithm only. In this algorithm, no specific items are required; it can be empty.

    Returns:
        AppendTaskOperator: The operator to append the selected task to the chosen tugboats with calculated start time and medium speeds, or None if no feasible assignment is found.
        dict: Empty dictionary, as no algorithm data is updated in this implementation.

    The algorithm proceeds as follows:
    1. Identify unassigned tasks (not in current_solution.task_tugboats or with empty tugboat lists).
    2. Sort unassigned tasks by task_min_horsepower in ascending order.
    3. If no unassigned tasks, return None, {}.
    4. Select the first task in the sorted list.
    5. Find the fewest tugboats (greedily by descending horsepower) that meet the horsepower requirement and constraints (max_tugs, fuel, time).
    6. For each potential tugboat, calculate arrival time at the task entrance and estimated fuel for transit and service.
    7. Check if the assignment is feasible: start time within window, completion within horizon, fuel within capacity.
    8. If feasible, return AppendTaskOperator with the selected tugboats, task, calculated start time, and medium speeds; else, return None, {}.
    9. The algorithm does not update algorithm_data; it returns {}.
    """
    speed_level = kwargs.get('speed_level', 1)  # Default to medium speed

    # Helper function to calculate current fuel used by a tugboat
    def calculate_fuel_used(k, solution, problem_state):
        fuel = 0.0
        route = solution.routes[k]
        if not route:
            return 0.0
        from_pos = 0
        for task in route:
            d_key = f'{from_pos}_{task}'
            if d_key not in problem_state['distance_matrix']:
                continue  # Skip invalid distances
            d = problem_state['distance_matrix'][d_key]
            l = solution.transit_speeds.get((k, from_pos, task), speed_level)
            phi = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * d * (problem_state['speed_values'][l] ** 2 / problem_state['speed_values'][1] ** 3)
            fuel += phi
            l_s = solution.task_service_speeds[task]
            d_s = problem_state['task_service_distance'][task - 1]
            psi = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * d_s * (problem_state['speed_values'][l_s] ** 2 / problem_state['speed_values'][1] ** 3)
            fuel += psi
            from_pos = task
        return fuel

    # Identify unassigned tasks
    unassigned_tasks = [s for s in range(1, problem_state['num_tasks'] + 1) if s not in problem_state['current_solution'].task_tugboats or len(problem_state['current_solution'].task_tugboats.get(s, [])) == 0]
    if not unassigned_tasks:
        return None, {}

    # Sort by horsepower ascending
    unassigned_tasks.sort(key=lambda s: problem_state['task_min_horsepower'][s - 1])

    next_task = unassigned_tasks[0]
    task_hp = problem_state['task_min_horsepower'][next_task - 1]
    max_tugs = problem_state['task_max_tugs'][next_task - 1]
    v_medium = problem_state['speed_values'][1]

    # Get available tugboats sorted by horsepower descending
    available_tugboats = list(range(problem_state['num_tugboats']))
    available_tugboats.sort(key=lambda k: problem_state['tugboat_horsepower'][k], reverse=True)

    # Greedily select fewest tugboats
    selected_tugboats = []
    sum_hp = 0.0
    for k in available_tugboats:
        if len(selected_tugboats) >= max_tugs:
            break
        selected_tugboats.append(k)
        sum_hp += problem_state['tugboat_horsepower'][k]
        if sum_hp >= task_hp:
            break
    if sum_hp < task_hp or len(selected_tugboats) > max_tugs:
        return None, {}  # No feasible combination

    # Check feasibility for selected tugboats
    arrival_times = []
    feasible = True
    for k in selected_tugboats:
        route = problem_state['current_solution'].routes[k]
        if route:
            from_pos = route[-1]
            last_task = route[-1]
            service_time = problem_state['task_service_distance'][last_task - 1] / problem_state['speed_values'][problem_state['current_solution'].task_service_speeds[last_task]]
            arrival_base = problem_state['current_solution'].task_start_times[last_task] + service_time
        else:
            from_pos = 0
            arrival_base = 0.0
        d_key = f'{from_pos}_{next_task}'
        if d_key not in problem_state['distance_matrix']:
            feasible = False
            break
        d = problem_state['distance_matrix'][d_key]
        t_transit = d / v_medium
        arrival_time = arrival_base + t_transit
        arrival_times.append(arrival_time)

        # Check fuel
        current_fuel = calculate_fuel_used(k, problem_state['current_solution'], problem_state)
        phi = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * d * (v_medium ** 2 / v_medium ** 3)
        d_s = problem_state['task_service_distance'][next_task - 1]
        psi = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * d_s * (v_medium ** 2 / v_medium ** 3)
        if current_fuel + phi + psi > problem_state['tugboat_fuel_capacity'][k]:
            feasible = False
            break

    if not feasible:
        return None, {}

    start_time = max(arrival_times) if arrival_times else 0.0
    a_s = problem_state['task_time_window_lower'][next_task - 1]
    b_s = problem_state['task_time_window_upper'][next_task - 1]
    T = problem_state['task_service_distance'][next_task - 1] / v_medium
    if start_time < a_s or start_time > b_s or start_time + T > problem_state['planning_horizon']:
        return None, {}

    # Create operator
    transit_speeds_to = [speed_level] * len(selected_tugboats)
    operator = AppendTaskOperator(
        tugboat_ids=selected_tugboats,
        task_id=next_task,
        start_time=start_time,
        service_speed=speed_level,
        transit_speeds_to=transit_speeds_to
    )
    return operator, {}
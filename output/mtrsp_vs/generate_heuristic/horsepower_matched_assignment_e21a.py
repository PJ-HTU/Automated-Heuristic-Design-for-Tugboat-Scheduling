from src.problems.mtrsp_vs.components import *
from itertools import combinations

def horsepower_matched_assignment_e21a(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """Horsepower-Matched Assignment heuristic for MTRSP-VS.
    
    This constructive heuristic builds a solution by:
    1. Sorting tasks by horsepower requirement in descending order (harder tasks first)
    2. For each task, selecting tugboats whose combined horsepower closely matches the requirement
    3. Using medium speed (level 1) for all operations as a balanced fuel-time tradeoff
    4. Preferring single-tugboat assignments when possible to reduce coordination complexity
    5. Scheduling tasks at the earliest feasible time to minimize tugboat idle time
    
    Hyperparameters:
    - service_speed (int, default=1): Speed level for service operations
    - transit_speed (int, default=1): Speed level for transit operations
    - overmatch_penalty (float, default=0.1): Penalty factor for over-allocating horsepower
    - max_overmatch_ratio (float, default=2.0): Maximum allowed horsepower overmatch ratio
    
    The algorithm will not return an operator when all tasks are assigned or no remaining task can be feasibly assigned.
    
    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - task_max_tugs (list[int]): Maximum tugboats allowed per task
            - task_min_horsepower (list[float]): Minimum horsepower required per task
            - task_time_window_lower (list[float]): Earliest start time per task
            - task_time_window_upper (list[float]): Latest start time per task
            - task_service_distance (list[float]): Service distance per task
            - tugboat_horsepower (list[float]): Horsepower of each tugboat
            - tugboat_fuel_capacity (list[float]): Fuel capacity of each tugboat
            - tugboat_alpha (list[float]): Service fuel consumption coefficient per tugboat
            - tugboat_beta (list[float]): Transit fuel consumption coefficient per tugboat
            - speed_values (list[float]): Speed values for each speed level
            - speed_power_coefficients (list[float]): Power coefficients for each speed level
            - distance_matrix (dict[str, float]): Distance between nodes
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current solution instance
        algorithm_data (dict): The algorithm dictionary for current algorithm only. In this algorithm, the following items are necessary:
            - tugboat_positions (list[int]): Current position of each tugboat
            - tugboat_times (list[float]): Current time of each tugboat
            - tugboat_fuel_used (list[float]): Fuel consumed by each tugboat
            - assigned_tasks (set[int]): Set of task IDs already assigned
            - sorted_task_ids (list[int]): Tasks sorted by horsepower requirement
        service_speed (int): Speed level for service operations (default=1)
        transit_speed (int): Speed level for transit operations (default=1)
        overmatch_penalty (float): Penalty for over-allocating horsepower (default=0.1)
        max_overmatch_ratio (float): Maximum horsepower overmatch allowed (default=2.0)
    
    Returns:
        AppendTaskOperator: Operator to append the selected task, or None if no feasible task
        dict: Updated algorithm_data with current tugboat states
    """
    service_speed = kwargs.get('service_speed', 1)
    transit_speed = kwargs.get('transit_speed', 1)
    overmatch_penalty = kwargs.get('overmatch_penalty', 0.1)
    max_overmatch_ratio = kwargs.get('max_overmatch_ratio', 2.0)
    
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
    
    if 'tugboat_positions' not in algorithm_data:
        algorithm_data['tugboat_positions'] = [-1] * num_tugboats
        algorithm_data['tugboat_times'] = [0.0] * num_tugboats
        algorithm_data['tugboat_fuel_used'] = [0.0] * num_tugboats
        algorithm_data['assigned_tasks'] = set(current_solution.task_tugboats.keys())
        task_hp_pairs = [(task_id + 1, task_min_horsepower[task_id]) for task_id in range(num_tasks)]
        task_hp_pairs.sort(key=lambda x: x[1], reverse=True)
        algorithm_data['sorted_task_ids'] = [task_id for task_id, _ in task_hp_pairs]
    
    tugboat_positions = algorithm_data['tugboat_positions']
    tugboat_times = algorithm_data['tugboat_times']
    tugboat_fuel_used = algorithm_data['tugboat_fuel_used']
    assigned_tasks = algorithm_data['assigned_tasks']
    sorted_task_ids = algorithm_data['sorted_task_ids']
    
    def calculate_fuel(tugboat_id, distance, speed_level, is_service):
        hp = tugboat_horsepower[tugboat_id]
        coeff = tugboat_alpha[tugboat_id] if is_service else tugboat_beta[tugboat_id]
        power_coeff = speed_power_coefficients[speed_level]
        speed = speed_values[speed_level]
        time = distance / speed
        fuel = coeff * power_coeff * hp * time
        return fuel
    
    def get_distance(from_node, to_node):
        key = f"{from_node}_{to_node}"
        return distance_matrix.get(key, 0.0)
    
    def select_tugboats_for_task(task_id):
        task_idx = task_id - 1
        required_hp = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        available = [(k, tugboat_horsepower[k]) for k in range(num_tugboats)]
        available.sort(key=lambda x: x[1], reverse=True)
        best_combination = None
        best_score = float('inf')
        for tugboat_id, hp in available:
            if hp >= required_hp:
                overmatch_ratio = hp / required_hp
                if overmatch_ratio <= max_overmatch_ratio:
                    score = (overmatch_ratio - 1.0) * overmatch_penalty
                    if score < best_score:
                        best_score = score
                        best_combination = [tugboat_id]
        if best_combination is None and max_tugs > 1:
            for num_tugs in range(2, min(max_tugs + 1, num_tugboats + 1)):
                for combo in combinations(range(num_tugboats), num_tugs):
                    total_hp = sum(tugboat_horsepower[k] for k in combo)
                    if total_hp >= required_hp:
                        overmatch_ratio = total_hp / required_hp
                        if overmatch_ratio <= max_overmatch_ratio:
                            score = (overmatch_ratio - 1.0) * overmatch_penalty + (num_tugs - 1) * 0.5
                            if score < best_score:
                                best_score = score
                                best_combination = list(combo)
        return (best_combination, best_score)
    
    for task_id in sorted_task_ids:
        if task_id in assigned_tasks:
            continue
        task_idx = task_id - 1
        tugboat_ids, _ = select_tugboats_for_task(task_id)
        if tugboat_ids is None:
            continue
        earliest_start = task_time_window_lower[task_idx]
        latest_start = task_time_window_upper[task_idx]
        arrival_times = []
        transit_fuels = []
        for tugboat_id in tugboat_ids:
            current_pos = tugboat_positions[tugboat_id]
            current_time = tugboat_times[tugboat_id]
            if current_pos == -1:
                transit_dist = get_distance(0, task_id)
            else:
                transit_dist = get_distance(current_pos, task_id)
            transit_time = transit_dist / speed_values[transit_speed]
            arrival_time = current_time + transit_time
            arrival_times.append(arrival_time)
            transit_fuel = calculate_fuel(tugboat_id, transit_dist, transit_speed, False)
            transit_fuels.append(transit_fuel)
        max_arrival = max(arrival_times) if arrival_times else 0.0
        actual_start = max(max_arrival, earliest_start)
        if actual_start > latest_start:
            continue
        service_time = task_service_distance[task_idx] / speed_values[service_speed]
        service_end = actual_start + service_time
        if service_end > planning_horizon:
            continue
        fuel_feasible = True
        for i, tugboat_id in enumerate(tugboat_ids):
            service_fuel = calculate_fuel(tugboat_id, task_service_distance[task_idx], service_speed, True)
            total_fuel = tugboat_fuel_used[tugboat_id] + transit_fuels[i] + service_fuel
            if total_fuel > tugboat_fuel_capacity[tugboat_id]:
                fuel_feasible = False
                break
        if not fuel_feasible:
            continue
        transit_speeds_to = [transit_speed] * len(tugboat_ids)
        transit_speeds_from = [transit_speed] * len(tugboat_ids)
        operator = AppendTaskOperator(tugboat_ids=tugboat_ids, task_id=task_id, start_time=actual_start, service_speed=service_speed, transit_speeds_to=transit_speeds_to, transit_speeds_from=transit_speeds_from)
        for i, tugboat_id in enumerate(tugboat_ids):
            tugboat_positions[tugboat_id] = task_id
            tugboat_times[tugboat_id] = service_end
            service_fuel = calculate_fuel(tugboat_id, task_service_distance[task_idx], service_speed, True)
            tugboat_fuel_used[tugboat_id] += transit_fuels[i] + service_fuel
        assigned_tasks.add(task_id)
        return operator, algorithm_data
    return None, {}
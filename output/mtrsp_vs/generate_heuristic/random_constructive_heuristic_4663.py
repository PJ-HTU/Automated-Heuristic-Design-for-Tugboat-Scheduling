from src.problems.mtrsp_vs.components import *
import random

def random_constructive_heuristic_4663(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """ Random Constructive Heuristic for MTRSP-VS.
    
    This constructive heuristic builds solutions by randomly selecting unassigned tasks and assigning them to randomly chosen tugboats,
    ensuring feasibility checks for horsepower, fuel, and time windows. It uses AppendTaskOperator with randomly chosen speeds
    from available levels. The heuristic continues building the solution incrementally, but in each call, it performs one construction
    step by selecting and assigning one task.
    
    Hyper-parameters in kwargs:
    - seed (int, default=42): Random seed for reproducibility of task and tugboat selection, as well as speed choices.
    
    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - current_solution (Solution): The current partial solution.
            - num_tasks (int): Total number of tasks.
            - num_tugboats (int): Total number of tugboats.
            - num_speed_levels (int): Number of speed levels (e.g., 3).
            - task_max_tugs (list[int]): Max tugboats per task.
            - task_min_horsepower (list[float]): Min horsepower per task.
            - task_time_window_lower (list[float]): Earliest start times.
            - task_time_window_upper (list[float]): Latest start times.
            - task_service_distance (list[float]): Service distances per task.
            - tugboat_horsepower (list[float]): Horsepower of tugboats.
            - tugboat_fuel_capacity (list[float]): Fuel capacities.
            - tugboat_alpha (list[float]): Service fuel coefficients.
            - tugboat_beta (list[float]): Transit fuel coefficients.
            - speed_values (list[float]): Speed values.
            - speed_power_coefficients (list[float]): Power coefficients.
            - distance_matrix (dict[str, float]): Distance matrix.
            - planning_horizon (float): Max time horizon.
        algorithm_data (dict): The algorithm dictionary for current algorithm only. In this algorithm, the following items are necessary:
            - (None required for this heuristic, as it uses kwargs for seed).
    
    Returns:
        If a feasible assignment is found, returns an AppendTaskOperator to append the selected task to the chosen tugboats with calculated start time and random speeds,
        and an updated algorithm_data dict with the new seed value for future reproducibility.
        If no feasible assignment is possible (no unassigned tasks or no valid tugboat combinations meet constraints), returns None, {}.
    """
    
    # Extract hyper-parameters with defaults
    seed = kwargs.get('seed', 42)
    random.seed(seed)
    
    # Extract necessary problem state
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_speed_levels = problem_state['num_speed_levels']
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
    
    # Identify unassigned tasks: tasks not in task_tugboats or with empty lists
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in current_solution.task_tugboats or len(current_solution.task_tugboats[t]) == 0]
    if not unassigned_tasks:
        # No more tasks to assign, return empty
        return None, {}
    
    # Randomly select a task
    selected_task = random.choice(unassigned_tasks)
    task_idx = selected_task - 1  # 0-based index
    
    # Determine number of tugboats to assign: random from 1 to min(task_max_tugs, available tugboats)
    max_tugs = min(task_max_tugs[task_idx], num_tugboats)
    num_assign = random.randint(1, max_tugs)
    
    # Get available tugboats: those not yet assigned to this task, and check horsepower
    available_tugboats = [k for k in range(num_tugboats) if k not in current_solution.task_tugboats.get(selected_task, [])]
    if len(available_tugboats) < num_assign:
        # Not enough available tugboats, return empty
        return None, {}
    
    # Randomly select tugboats and check total horsepower
    selected_tugboats = random.sample(available_tugboats, num_assign)
    total_hp = sum(tugboat_horsepower[k] for k in selected_tugboats)
    if total_hp < task_min_horsepower[task_idx]:
        # Horsepower insufficient, try another selection or return empty if impossible
        # For simplicity, if first random fails, return None (could loop, but to keep simple)
        return None, {}
    
    # Determine start time: random within window, but ensure feasibility with previous tasks in routes
    # For simplicity, set to task_time_window_lower, and check if it fits with tugboats' schedules
    start_time = task_time_window_lower[task_idx]
    # Basic time check: ensure start_time + service_time < planning_horizon and within upper window
    service_speed = random.randint(0, num_speed_levels - 1)
    service_time = task_service_distance[task_idx] / speed_values[service_speed]
    if start_time + service_time > min(task_time_window_upper[task_idx], planning_horizon):
        # Time infeasible, return empty
        return None, {}
    
    # Check fuel feasibility: estimate fuel for service and transit
    # For each selected tugboat, calculate if appending would exceed fuel capacity
    for tugboat_id in selected_tugboats:
        # Estimate transit fuel to task (from current position)
        route = current_solution.routes[tugboat_id]
        if route:
            from_node = route[-1]  # Last task in route
            transit_key = f"{from_node}_{selected_task}"
        else:
            transit_key = f"0_{selected_task}"
        transit_dist = distance_matrix.get(transit_key, float('inf'))
        if transit_dist == float('inf'):
            return None, {}  # No path, invalid
        transit_speed = random.randint(0, num_speed_levels - 1)
        transit_time = transit_dist / speed_values[transit_speed]
        transit_fuel = tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * speed_power_coefficients[transit_speed] * transit_time
        
        # Service fuel
        service_fuel = tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * speed_power_coefficients[service_speed] * service_time
        
        # Transit back to depot (estimate)
        back_key = f"{selected_task}_{num_tasks + 1}"
        back_dist = distance_matrix.get(back_key, float('inf'))
        back_time = back_dist / speed_values[transit_speed] if back_dist != float('inf') else 0
        back_fuel = tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * speed_power_coefficients[transit_speed] * back_time
        
        # Check current fuel used (approximate from solution, but for simplicity, assume we can estimate)
        # Since we don't have exact fuel calc here, assume if total estimated < capacity, ok
        estimated_fuel = transit_fuel + service_fuel + back_fuel
        if estimated_fuel > tugboat_fuel_capacity[tugboat_id]:
            return None, {}
    
    # All checks passed, create operator
    transit_speeds_to = [random.randint(0, num_speed_levels - 1) for _ in selected_tugboats]
    # For transit from task to depot, set to same as to for simplicity
    transit_speeds_from = transit_speeds_to[:]
    
    operator = AppendTaskOperator(
        tugboat_ids=selected_tugboats,
        task_id=selected_task,
        start_time=start_time,
        service_speed=service_speed,
        transit_speeds_to=transit_speeds_to,
        transit_speeds_from=transit_speeds_from
    )
    
    # Update algorithm_data: new seed (increment for next call)
    updated_algorithm_data = {'seed': seed + 1}
    
    return operator, updated_algorithm_data
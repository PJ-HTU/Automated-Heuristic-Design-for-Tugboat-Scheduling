from src.problems.mtrsp_vs.components import *
from itertools import combinations

def time_window_slack_prioritized_with_dynamic_speed_1d03(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """Time-Window Slack Prioritized with Dynamic Speed heuristic for MTRSP-VS.
    
    This constructive heuristic builds a solution by iteratively adding tasks in order of
    time window slack (tighter windows first). For each task, it dynamically selects the
    slowest feasible speed level that satisfies time and fuel constraints.
    
    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - task_max_tugs (list[int]): Maximum tugboats per task
            - task_min_horsepower (list[float]): Minimum horsepower per task
            - task_time_window_lower (list[float]): Earliest start times
            - task_time_window_upper (list[float]): Latest start times
            - task_service_distance (list[float]): Service distances
            - tugboat_horsepower (list[float]): Tugboat horsepower values
            - tugboat_fuel_capacity (list[float]): Tugboat fuel capacities
            - tugboat_alpha (list[float]): Service fuel coefficients
            - tugboat_beta (list[float]): Transit fuel coefficients
            - speed_values (list[float]): Speed values for each level
            - speed_power_coefficients (list[float]): Power coefficients for each speed
            - distance_matrix (dict[str, float]): Distance matrix
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current solution instance
        algorithm_data (dict): Not used in this algorithm
        **kwargs: Hyper-parameters:
            - fuel_safety_margin (float, default=0.95): Safety margin for fuel capacity
    
    Returns:
        AppendTaskOperator or None: Operator to append the next task, or None if no feasible task.
        dict: Empty dictionary (no algorithm state to update).
    """
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.95)
    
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
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    remaining_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not remaining_tasks:
        return None, {}
    
    task_slack = [(task_time_window_upper[t - 1] - task_time_window_lower[t - 1], t) for t in remaining_tasks]
    task_slack.sort()
    
    def calculate_fuel(tugboat_id, distance, is_service, speed_level):
        hp = tugboat_horsepower[tugboat_id]
        coeff = tugboat_alpha[tugboat_id] if is_service else tugboat_beta[tugboat_id]
        power_coeff = speed_power_coefficients[speed_level]
        speed = speed_values[speed_level]
        time = distance / speed
        return coeff * power_coeff * hp * time
    
    def get_tugboat_fuel_usage(tugboat_id):
        total_fuel = 0.0
        route = current_solution.routes[tugboat_id]
        if not route:
            return 0.0
        
        first_task = route[0]
        transit_key = (tugboat_id, -1, first_task)
        if transit_key in current_solution.transit_speeds:
            dist_key = f'0_{first_task}'
            if dist_key in distance_matrix:
                total_fuel += calculate_fuel(tugboat_id, distance_matrix[dist_key], False, current_solution.transit_speeds[transit_key])
        
        for i, task_id in enumerate(route):
            if task_id in current_solution.task_service_speeds:
                total_fuel += calculate_fuel(tugboat_id, task_service_distance[task_id - 1], True, current_solution.task_service_speeds[task_id])
            
            if i < len(route) - 1:
                next_task = route[i + 1]
                transit_key = (tugboat_id, task_id, next_task)
                if transit_key in current_solution.transit_speeds:
                    dist_key = f'{task_id}_{next_task}'
                    if dist_key in distance_matrix:
                        total_fuel += calculate_fuel(tugboat_id, distance_matrix[dist_key], False, current_solution.transit_speeds[transit_key])
            else:
                transit_key = (tugboat_id, task_id, num_tasks)
                if transit_key in current_solution.transit_speeds:
                    dist_key = f'{task_id}_{num_tasks + 1}'
                    if dist_key in distance_matrix:
                        total_fuel += calculate_fuel(tugboat_id, distance_matrix[dist_key], False, current_solution.transit_speeds[transit_key])
        
        return total_fuel
    
    def get_earliest_arrival(tugboat_id, task_id, transit_speed_level):
        route = current_solution.routes[tugboat_id]
        if not route:
            dist_key = f'0_{task_id}'
            if dist_key in distance_matrix:
                return distance_matrix[dist_key] / speed_values[transit_speed_level]
            return 0.0
        
        last_task = route[-1]
        last_start = current_solution.task_start_times.get(last_task, 0.0)
        last_service_speed = current_solution.task_service_speeds.get(last_task, 1)
        last_service_time = task_service_distance[last_task - 1] / speed_values[last_service_speed]
        last_completion = last_start + last_service_time
        
        dist_key = f'{last_task}_{task_id}'
        if dist_key in distance_matrix:
            return last_completion + distance_matrix[dist_key] / speed_values[transit_speed_level]
        return last_completion
    
    for slack, task_id in task_slack:
        task_idx = task_id - 1
        max_tugs = task_max_tugs[task_idx]
        min_hp = task_min_horsepower[task_idx]
        service_dist = task_service_distance[task_idx]
        earliest_start = task_time_window_lower[task_idx]
        latest_start = task_time_window_upper[task_idx]
        
        best_assignment = None
        
        for num_tugs in range(1, min(max_tugs, num_tugboats) + 1):
            for tug_combo in combinations(range(num_tugboats), num_tugs):
                total_hp = sum(tugboat_horsepower[k] for k in tug_combo)
                if total_hp < min_hp:
                    continue
                
                for service_speed in range(len(speed_values)):
                    service_time = service_dist / speed_values[service_speed]
                    
                    transit_config = []
                    max_arrival = 0.0
                    feasible = True
                    
                    for k in tug_combo:
                        found = False
                        for transit_speed in range(len(speed_values)):
                            arrival = get_earliest_arrival(k, task_id, transit_speed)
                            if arrival > latest_start:
                                continue
                            
                            route = current_solution.routes[k]
                            dist_key = f'{route[-1]}_{task_id}' if route else f'0_{task_id}'
                            transit_fuel = calculate_fuel(k, distance_matrix.get(dist_key, 0.0), False, transit_speed) if dist_key in distance_matrix else 0.0
                            
                            return_dist_key = f'{task_id}_{num_tasks + 1}'
                            return_fuel = calculate_fuel(k, distance_matrix.get(return_dist_key, 0.0), False, 1) if return_dist_key in distance_matrix else 0.0
                            
                            current_fuel = get_tugboat_fuel_usage(k)
                            new_fuel = transit_fuel + calculate_fuel(k, service_dist, True, service_speed) + return_fuel
                            
                            if current_fuel + new_fuel <= tugboat_fuel_capacity[k] * fuel_safety_margin:
                                transit_config.append(transit_speed)
                                max_arrival = max(max_arrival, arrival)
                                found = True
                                break
                        
                        if not found:
                            feasible = False
                            break
                    
                    if not feasible:
                        continue
                    
                    start_time = max(max_arrival, earliest_start)
                    if start_time + service_time > planning_horizon:
                        continue
                    
                    best_assignment = (list(tug_combo), start_time, service_speed, transit_config)
                    break
                
                if best_assignment is not None:
                    break
            
            if best_assignment is not None:
                break
        
        if best_assignment is not None:
            tug_ids, start_time, service_speed, transit_speeds = best_assignment
            return AppendTaskOperator(tugboat_ids=tug_ids, task_id=task_id, start_time=start_time, service_speed=service_speed, transit_speeds_to=transit_speeds, transit_speeds_from=1), {}
    
    return None, {}
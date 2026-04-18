from src.problems.mtrsp_vs.components import *

def fuel_efficient_greedy_with_slow_speed_a99b(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator | None, dict]:
    """Fuel-Efficient Greedy with Slow Speed heuristic for MTRSP-VS.
    
    This heuristic implements a greedy constructive approach that prioritizes fuel efficiency:
    1. Calculate fuel efficiency score for each task: (task_min_horsepower × task_service_distance) / time_window_width
    2. Sort tasks by efficiency score (ascending - lower is better)
    3. Use slow speed (level 0) for all operations to minimize fuel consumption
    4. Assign minimum tugboats needed to meet horsepower requirements
    5. Schedule tasks as early as feasible to minimize waiting time
    
    Args:
        problem_state (dict): Problem state containing num_tasks, num_tugboats, task_min_horsepower, task_service_distance, task_time_window_lower, task_time_window_upper, task_max_tugs, tugboat_horsepower, tugboat_fuel_capacity, tugboat_alpha, tugboat_beta, speed_values, speed_power_coefficients, distance_matrix, planning_horizon, current_solution
        algorithm_data (dict): Contains sorted_task_indices and next_task_index
        **kwargs: fuel_buffer_ratio (default=0.95)
    
    Returns:
        AppendTaskOperator or None: Operator to add next fuel-efficient task
        dict: Updated algorithm_data
    """
    
    fuel_buffer_ratio = kwargs.get('fuel_buffer_ratio', 0.95)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_service_distance = problem_state['task_service_distance']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    speed_values = problem_state['speed_values']
    speed_power_coefficients = problem_state['speed_power_coefficients']
    distance_matrix = problem_state['distance_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    if 'sorted_task_indices' not in algorithm_data:
        fuel_efficiency_scores = []
        for task_idx in range(num_tasks):
            task_id = task_idx + 1
            time_window_width = max(0.01, task_time_window_upper[task_idx] - task_time_window_lower[task_idx])
            score = (task_min_horsepower[task_idx] * task_service_distance[task_idx]) / time_window_width
            fuel_efficiency_scores.append((score, task_id))
        fuel_efficiency_scores.sort(key=lambda x: x[0])
        sorted_task_indices = [task_id for _, task_id in fuel_efficiency_scores]
        algorithm_data = {'sorted_task_indices': sorted_task_indices, 'next_task_index': 0}
    
    sorted_task_indices = algorithm_data['sorted_task_indices']
    next_task_index = algorithm_data['next_task_index']
    
    if next_task_index >= len(sorted_task_indices):
        return None, algorithm_data
    
    task_id = sorted_task_indices[next_task_index]
    task_idx = task_id - 1
    
    if task_id in current_solution.task_tugboats:
        return None, {'sorted_task_indices': sorted_task_indices, 'next_task_index': next_task_index + 1}
    
    service_speed = 0
    transit_speed = 0
    slow_speed_value = speed_values[0]
    slow_power_coeff = speed_power_coefficients[0]
    service_time = task_service_distance[task_idx] / slow_speed_value
    
    tugboat_hp_sorted = sorted(enumerate(tugboat_horsepower), key=lambda x: x[1], reverse=True)
    max_tugs_allowed = task_max_tugs[task_idx]
    required_hp = task_min_horsepower[task_idx]
    
    for num_tugs in range(1, max_tugs_allowed + 1):
        selected_tugboats = []
        total_hp = 0
        for tug_idx, hp in tugboat_hp_sorted:
            if len(selected_tugboats) >= num_tugs:
                break
            selected_tugboats.append(tug_idx)
            total_hp += hp
        
        if total_hp < required_hp:
            continue
        
        earliest_possible_start = task_time_window_lower[task_idx]
        feasible = True
        
        for tug_idx in selected_tugboats:
            route = current_solution.routes[tug_idx]
            if len(route) == 0:
                current_position = 0
                current_time = 0.0
            else:
                last_task_id = route[-1]
                last_task_idx = last_task_id - 1
                current_position = last_task_id
                last_start_time = current_solution.task_start_times[last_task_id]
                last_service_speed = current_solution.task_service_speeds[last_task_id]
                last_service_time = task_service_distance[last_task_idx] / speed_values[last_service_speed]
                current_time = last_start_time + last_service_time
            
            distance_key = f'0_{task_id}' if current_position == 0 else f'{current_position}_{task_id}'
            transit_distance = distance_matrix.get(distance_key, 0.0)
            transit_time = transit_distance / slow_speed_value
            tugboat_earliest_start = current_time + transit_time
            earliest_possible_start = max(earliest_possible_start, tugboat_earliest_start)
        
        if earliest_possible_start > task_time_window_upper[task_idx]:
            feasible = False
        if earliest_possible_start + service_time > planning_horizon:
            feasible = False
        
        if not feasible:
            continue
        
        for tug_idx in selected_tugboats:
            hp = tugboat_horsepower[tug_idx]
            alpha = tugboat_alpha[tug_idx]
            beta = tugboat_beta[tug_idx]
            capacity = tugboat_fuel_capacity[tug_idx]
            
            service_fuel = alpha * slow_power_coeff * hp * service_time
            route = current_solution.routes[tug_idx]
            current_position = 0 if len(route) == 0 else route[-1]
            distance_key = f'0_{task_id}' if current_position == 0 else f'{current_position}_{task_id}'
            transit_distance = distance_matrix.get(distance_key, 0.0)
            transit_time = transit_distance / slow_speed_value
            transit_fuel = beta * slow_power_coeff * hp * transit_time
            
            return_distance_key = f'{task_id}_{num_tasks + 1}'
            return_distance = distance_matrix.get(return_distance_key, 0.0)
            return_time = return_distance / slow_speed_value
            return_fuel = beta * slow_power_coeff * hp * return_time
            
            total_new_fuel = service_fuel + transit_fuel + return_fuel
            if total_new_fuel > capacity * fuel_buffer_ratio:
                feasible = False
                break
        
        if feasible:
            return AppendTaskOperator(
                tugboat_ids=selected_tugboats,
                task_id=task_id,
                start_time=earliest_possible_start,
                service_speed=service_speed,
                transit_speeds_to=transit_speed,
                transit_speeds_from=transit_speed
            ), {'sorted_task_indices': sorted_task_indices, 'next_task_index': next_task_index + 1}
    
    return None, {'sorted_task_indices': sorted_task_indices, 'next_task_index': next_task_index + 1}
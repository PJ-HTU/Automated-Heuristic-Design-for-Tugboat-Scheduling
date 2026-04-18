from src.problems.mtrsp_vs.components import *
from typing import Union


def earliest_deadline_first_with_fast_speed_0b4f(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, None], dict]:
    """Earliest Deadline First with Fast Speed heuristic for MTRSP-VS.
    
    This constructive heuristic builds a solution by:
    1. Sorting unassigned tasks by their latest start time (b_s) in ascending order (earliest deadline first)
    2. For each task in order, attempting to assign tugboats with sufficient combined horsepower
    3. Using fast speed (level 2) for both service and transit operations to maximize task completion
    4. Scheduling tasks as early as possible within their time windows
    5. Skipping tasks that violate fuel capacity, time window, or planning horizon constraints
    
    The strategy prioritizes urgent tasks (tight deadlines) and uses maximum speed to fit more tasks
    within the planning horizon, trading fuel efficiency for task completion count.
    
    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks in the problem
            - num_tugboats (int): Total number of available tugboats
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
            - planning_horizon (float): Maximum time available
            - current_solution (Solution): Current solution instance
            
        algorithm_data (dict): The algorithm dictionary for current algorithm only. This algorithm does not require
            any persistent algorithm data and operates statelessly on each call.
            
        **kwargs: Hyper-parameters for this heuristic:
            - fast_speed_level (int, default=2): Speed level index to use (2=fast by default)
            - fuel_safety_margin (float, default=0.95): Maximum fraction of fuel capacity to use (0.0-1.0)
            - prefer_single_tugboat (bool, default=True): Whether to prefer single-tugboat assignments when possible
    
    Returns:
        - AppendTaskOperator or None: Operator to add the next task to the solution, or None if no feasible task found
        - dict: Empty dictionary (no algorithm data to update)
        
    Returns None if:
        - All tasks are already assigned in the current solution
        - No remaining task can be feasibly assigned due to fuel, time, or capacity constraints
    """
    
    fast_speed_level = kwargs.get('fast_speed_level', 2)
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.95)
    prefer_single_tugboat = kwargs.get('prefer_single_tugboat', True)
    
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
    
    remaining_tasks = []
    for task_id in range(1, num_tasks + 1):
        if task_id not in assigned_tasks:
            latest_start = task_time_window_upper[task_id - 1]
            remaining_tasks.append((latest_start, task_id))
    
    if not remaining_tasks:
        return None, {}
    
    remaining_tasks.sort()
    
    tugboat_states = []
    for k in range(num_tugboats):
        if len(current_solution.routes[k]) == 0:
            tugboat_states.append({'fuel_consumed': 0.0, 'last_position': 0, 'available_time': 0.0})
        else:
            fuel_consumed = 0.0
            route = current_solution.routes[k]
            last_task = route[-1]
            
            for task_id in route:
                if task_id in current_solution.task_service_speeds:
                    service_speed_level = current_solution.task_service_speeds[task_id]
                    service_distance = task_service_distance[task_id - 1]
                    service_time = service_distance / speed_values[service_speed_level]
                    service_fuel = tugboat_alpha[k] * speed_power_coefficients[service_speed_level] * tugboat_horsepower[k] * service_time
                    fuel_consumed += service_fuel
            
            for arc_key, transit_speed_level in current_solution.transit_speeds.items():
                tugboat_id, from_node, to_node = arc_key
                if tugboat_id == k:
                    if from_node == -1:
                        dist_key = f'0_{to_node}'
                    elif to_node == num_tasks:
                        dist_key = f'{from_node}_{num_tasks + 1}'
                    else:
                        dist_key = f'{from_node}_{to_node}'
                    
                    if dist_key in distance_matrix:
                        transit_distance = distance_matrix[dist_key]
                        transit_time = transit_distance / speed_values[transit_speed_level]
                        transit_fuel = tugboat_beta[k] * speed_power_coefficients[transit_speed_level] * tugboat_horsepower[k] * transit_time
                        fuel_consumed += transit_fuel
            
            if last_task in current_solution.task_start_times and last_task in current_solution.task_service_speeds:
                last_start = current_solution.task_start_times[last_task]
                last_service_speed = current_solution.task_service_speeds[last_task]
                last_service_time = task_service_distance[last_task - 1] / speed_values[last_service_speed]
                available_time = last_start + last_service_time
            else:
                available_time = 0.0
            
            tugboat_states.append({'fuel_consumed': fuel_consumed, 'last_position': last_task, 'available_time': available_time})
    
    for _, task_id in remaining_tasks:
        task_idx = task_id - 1
        required_hp = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        earliest_start = task_time_window_lower[task_idx]
        latest_start = task_time_window_upper[task_idx]
        service_distance = task_service_distance[task_idx]
        service_time = service_distance / speed_values[fast_speed_level]
        
        candidate_assignments = []
        
        if prefer_single_tugboat and max_tugs >= 1:
            for k in range(num_tugboats):
                if tugboat_horsepower[k] >= required_hp:
                    candidate_assignments.append([k])
        
        if not candidate_assignments and max_tugs > 1:
            tugboat_hp_sorted = sorted(range(num_tugboats), key=lambda k: tugboat_horsepower[k], reverse=True)
            selected_tugs = []
            total_hp = 0.0
            
            for k in tugboat_hp_sorted:
                if total_hp >= required_hp:
                    break
                if len(selected_tugs) < max_tugs:
                    selected_tugs.append(k)
                    total_hp += tugboat_horsepower[k]
            
            if total_hp >= required_hp:
                candidate_assignments.append(sorted(selected_tugs))
        
        for tugboat_assignment in candidate_assignments:
            feasible = True
            earliest_arrival = 0.0
            
            for k in tugboat_assignment:
                last_pos = tugboat_states[k]['last_position']
                if last_pos == 0:
                    transit_key = f'0_{task_id}'
                else:
                    transit_key = f'{last_pos}_{task_id}'
                
                transit_distance = distance_matrix.get(transit_key, 0.0)
                transit_time = transit_distance / speed_values[fast_speed_level]
                transit_fuel = tugboat_beta[k] * speed_power_coefficients[fast_speed_level] * tugboat_horsepower[k] * transit_time
                service_fuel = tugboat_alpha[k] * speed_power_coefficients[fast_speed_level] * tugboat_horsepower[k] * service_time
                
                return_key = f'{task_id}_{num_tasks + 1}'
                return_distance = distance_matrix.get(return_key, 0.0)
                return_time = return_distance / speed_values[fast_speed_level]
                return_fuel = tugboat_beta[k] * speed_power_coefficients[fast_speed_level] * tugboat_horsepower[k] * return_time
                
                total_fuel = tugboat_states[k]['fuel_consumed'] + transit_fuel + service_fuel + return_fuel
                
                if total_fuel > tugboat_fuel_capacity[k] * fuel_safety_margin:
                    feasible = False
                    break
                
                arrival_time = tugboat_states[k]['available_time'] + transit_time
                earliest_arrival = max(earliest_arrival, arrival_time)
            
            if not feasible:
                continue
            
            task_start_time = max(earliest_arrival, earliest_start)
            
            if task_start_time > latest_start:
                continue
            
            task_completion_time = task_start_time + service_time
            if task_completion_time > planning_horizon:
                continue
            
            return AppendTaskOperator(tugboat_ids=tugboat_assignment, task_id=task_id, start_time=task_start_time, service_speed=fast_speed_level, transit_speeds_to=fast_speed_level, transit_speeds_from=fast_speed_level), {}
    
    return None, {}
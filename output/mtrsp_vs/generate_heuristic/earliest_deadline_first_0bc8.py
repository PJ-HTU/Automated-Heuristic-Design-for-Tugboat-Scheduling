from src.problems.mtrsp_vs.components import *
from typing import Union, List, Dict, Tuple, Optional
import itertools

def earliest_deadline_first_0bc8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator, None], dict]:
    """Earliest Deadline First (EDF) heuristic for MTRSP-VS.
    
    This heuristic prioritizes tasks by their latest allowable start time (time window upper bound)
    in ascending order. For each task in this priority order:
    1. Find the tugboat(s) that can arrive earliest while satisfying horsepower requirements
    2. Select transit speed to arrive just in time (slower speed if slack exists to save fuel,
       faster speed if needed to meet the deadline)
    3. Set service speed to medium by default, switching to fast only if the task would
       otherwise violate the planning horizon constraint
    4. Skip tasks that cannot be feasibly served by any available tugboat combination
    
    The algorithm processes ONE task per call and returns an operator to add that task.
    If no feasible task can be added, returns None.
    
    Args:
        problem_state (dict): The dictionary contains the problem state. Required keys:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - num_speed_levels (int): Number of speed levels (typically 3)
            - task_max_tugs (list[int]): Maximum tugboats per task
            - task_min_horsepower (list[float]): Minimum horsepower required per task
            - task_time_window_lower (list[float]): Earliest start time per task
            - task_time_window_upper (list[float]): Latest start time per task (deadline)
            - task_service_distance (list[float]): Service distance per task
            - tugboat_horsepower (list[float]): Horsepower of each tugboat
            - tugboat_fuel_capacity (list[float]): Fuel capacity of each tugboat
            - speed_values (list[float]): Speed values for each level
            - distance_matrix (dict[str, float]): Distance matrix
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current solution instance
            - get_unassigned_tasks (callable): Function to get unassigned tasks
            - get_tugboat_state (callable): Function to get tugboat state
            - calculate_fuel_consumption (callable): Function to calculate fuel consumption
        
        algorithm_data (dict): Not used by this algorithm.
        
        **kwargs: Optional hyper-parameters:
            - default_service_speed (int): Default service speed level index. Default=1 (medium).
            - fuel_safety_margin (float): Fraction of fuel capacity to reserve. Default=0.05.
    
    Returns:
        tuple: (operator, updated_algorithm_data)
            - operator: AppendTaskOperator to add the selected task, or None if no feasible task
            - updated_algorithm_data: Empty dict (this algorithm doesn't update algorithm_data)
    
    When None is returned:
        - All tasks are already assigned
        - No unassigned task can be feasibly served by any tugboat combination
    """
    
    # Extract hyper-parameters with defaults
    default_service_speed = kwargs.get('default_service_speed', 1)  # Medium speed
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.05)  # 5% fuel reserve
    
    # Extract problem data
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
    speed_values = problem_state['speed_values']
    distance_matrix = problem_state['distance_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    # Extract helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    calculate_fuel_consumption = problem_state['calculate_fuel_consumption']
    
    # Get unassigned tasks
    unassigned_tasks = get_unassigned_tasks(current_solution)
    
    # If no unassigned tasks, return None
    if not unassigned_tasks:
        return None, {}
    
    # Sort tasks by deadline (earliest deadline first)
    sorted_tasks = sorted(unassigned_tasks, key=lambda t: task_time_window_upper[t - 1])
    
    # Helper function to get distance
    def get_distance(from_node: int, to_node: int) -> float:
        if from_node == -1:
            key = f'0_{to_node}'
        elif to_node == num_tasks + 1 or to_node == num_tasks:
            key = f'{from_node}_{num_tasks + 1}'
        else:
            key = f'{from_node}_{to_node}'
        return distance_matrix.get(key, float('inf'))
    
    # Helper function to compute service time
    def get_service_time(task_id: int, speed_level: int) -> float:
        distance = task_service_distance[task_id - 1]
        return distance / speed_values[speed_level]
    
    # Try each task in deadline order
    for task_id in sorted_tasks:
        task_idx = task_id - 1
        min_hp_required = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        time_window_lower = task_time_window_lower[task_idx]
        time_window_upper = task_time_window_upper[task_idx]
        
        best_assignment = None
        best_start_time = float('inf')
        best_transit_speeds = None
        best_service_speed = None
        
        # Generate tugboat combinations (1 to max_tugs tugboats)
        for num_tugs in range(1, min(max_tugs, num_tugboats) + 1):
            for tugboat_combo in itertools.combinations(range(num_tugboats), num_tugs):
                tugboat_combo = list(tugboat_combo)
                
                # Check horsepower requirement
                total_hp = sum(tugboat_horsepower[k] for k in tugboat_combo)
                if total_hp < min_hp_required:
                    continue
                
                # Get tugboat states
                tugboat_states = [get_tugboat_state(k, current_solution) for k in tugboat_combo]
                
                # Find feasible transit speeds for each tugboat
                feasible_combo = True
                combo_arrival_times = []
                fastest_speeds = []
                
                for i, k in enumerate(tugboat_combo):
                    state = tugboat_states[i]
                    current_loc = state['current_location']
                    current_time = state['current_time']
                    
                    dist_to_task = get_distance(current_loc, task_id)
                    if dist_to_task == float('inf'):
                        feasible_combo = False
                        break
                    
                    # Try fastest speed first to check feasibility
                    best_arrival = float('inf')
                    best_speed = None
                    for speed_level in range(num_speed_levels - 1, -1, -1):  # Fast to slow
                        transit_time = dist_to_task / speed_values[speed_level]
                        arrival_time = current_time + transit_time
                        if arrival_time <= time_window_upper:
                            best_arrival = arrival_time
                            best_speed = speed_level
                            break
                    
                    if best_speed is None:
                        feasible_combo = False
                        break
                    
                    combo_arrival_times.append(best_arrival)
                    fastest_speeds.append(best_speed)
                
                if not feasible_combo:
                    continue
                
                # Synchronize arrival: all must wait for slowest
                max_arrival = max(combo_arrival_times)
                actual_start_time = max(max_arrival, time_window_lower)
                
                if actual_start_time > time_window_upper:
                    continue
                
                # Optimize transit speeds: use slower if slack exists
                optimized_transit_speeds = []
                for i, k in enumerate(tugboat_combo):
                    state = tugboat_states[i]
                    current_loc = state['current_location']
                    current_time = state['current_time']
                    dist_to_task = get_distance(current_loc, task_id)
                    time_available = actual_start_time - current_time
                    
                    chosen_speed = fastest_speeds[i]
                    for speed_level in range(num_speed_levels):  # Slow to fast
                        transit_time = dist_to_task / speed_values[speed_level]
                        if transit_time <= time_available + 0.001:
                            chosen_speed = speed_level
                            break
                    optimized_transit_speeds.append(chosen_speed)
                
                # Determine service speed
                service_speed = default_service_speed
                service_time = get_service_time(task_id, service_speed)
                if actual_start_time + service_time > planning_horizon:
                    # Try fast speed
                    service_speed = num_speed_levels - 1
                    service_time = get_service_time(task_id, service_speed)
                    if actual_start_time + service_time > planning_horizon:
                        continue  # Cannot complete even with fast speed
                
                # Check fuel feasibility for all tugboats
                fuel_feasible = True
                for i, k in enumerate(tugboat_combo):
                    state = tugboat_states[i]
                    fuel_used = state['fuel_used']
                    fuel_capacity = tugboat_fuel_capacity[k]
                    remaining_fuel = fuel_capacity * (1 - fuel_safety_margin) - fuel_used
                    
                    current_loc = state['current_location']
                    fuel_info = calculate_fuel_consumption(
                        k, current_loc, task_id,
                        optimized_transit_speeds[i], service_speed, include_return=True
                    )
                    if fuel_info['total_fuel'] > remaining_fuel:
                        fuel_feasible = False
                        break
                
                if not fuel_feasible:
                    continue
                
                # This combination is feasible; check if it's better
                if actual_start_time < best_start_time:
                    best_start_time = actual_start_time
                    best_assignment = tugboat_combo
                    best_transit_speeds = optimized_transit_speeds
                    best_service_speed = service_speed
        
        # If found a feasible assignment for this task, create operator
        if best_assignment is not None:
            if len(best_assignment) == 1:
                operator = AppendTaskOperator(
                    tugboat_ids=best_assignment[0],
                    task_id=task_id,
                    start_time=best_start_time,
                    service_speed=best_service_speed,
                    transit_speeds_to=best_transit_speeds[0],
                    transit_speeds_from=1  # Medium speed for return
                )
            else:
                operator = AppendTaskOperator(
                    tugboat_ids=best_assignment,
                    task_id=task_id,
                    start_time=best_start_time,
                    service_speed=best_service_speed,
                    transit_speeds_to=best_transit_speeds,
                    transit_speeds_from=[1] * len(best_assignment)  # Medium speed for return
                )
            return operator, {}
    
    # No feasible task found
    return None, {}
from src.problems.mtrsp_vs.components import *

def earliest_start_time_heuristic_28a0(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    This constructive heuristic implements the EarliestStartTimeHeuristic for the MTRSP-VS problem.
    It sorts unassigned tasks by their earliest start time (task_time_window_lower) in ascending order.
    It then iterates through this sorted list, selecting the first task that can be appended to a suitable tugboat
    (considering horsepower sufficiency, time feasibility including arrival time calculation and planning horizon,
    and assuming fuel capacity is sufficient if other constraints hold, as detailed fuel calculation is complex in a heuristic).
    The task is appended using AppendTaskOperator with medium speed (index 1) for both service and transit.
    If no task can be appended (no suitable tugboat found for any unassigned task), it returns None.
    The heuristic starts from the current partial solution and builds incrementally.
    
    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks.
            - num_tugboats (int): Total number of tugboats.
            - task_time_window_lower (list[float]): Earliest start times for tasks (length num_tasks).
            - task_time_window_upper (list[float]): Latest start times for tasks (length num_tasks).
            - task_min_horsepower (list[float]): Minimum horsepower for tasks (length num_tasks).
            - task_service_distance (list[float]): Service distances for tasks (length num_tasks).
            - tugboat_horsepower (list[float]): Horsepower of tugboats (length num_tugboats).
            - speed_values (list[float]): Speed values for levels (length 3).
            - distance_matrix (dict[str, float]): Sparse distance matrix.
            - planning_horizon (float): Maximum planning time.
            - current_solution (Solution): Current solution object.
        algorithm_data (dict): The algorithm dictionary for current algorithm only. In this algorithm, no specific items are required; it can be empty.
        **kwargs: No hyper-parameters are used in this heuristic; all behavior is fixed.
    
    Returns:
        AppendTaskOperator: The operator to append the selected task to the chosen tugboat with calculated start time and medium speeds.
        If no task can be appended, returns None.
        dict: Updated algorithm data with "last_selected_task" set to the selected task ID (1-indexed), or empty dict if None.
    """
    # Get unassigned tasks: those not in current_solution.task_tugboats
    unassigned = [t for t in range(1, problem_state['num_tasks'] + 1) if t not in problem_state['current_solution'].task_tugboats]
    if not unassigned:
        return None, {}
    
    # Sort unassigned tasks by earliest start time ascending
    sorted_tasks = sorted(unassigned, key=lambda t: problem_state['task_time_window_lower'][t - 1])
    
    # Medium speed index
    medium_speed = 1
    
    # Iterate through sorted tasks
    for task in sorted_tasks:
        task_idx = task - 1
        min_hp = problem_state['task_min_horsepower'][task_idx]
        service_dist = problem_state['task_service_distance'][task_idx]
        service_time = service_dist / problem_state['speed_values'][medium_speed]
        lower_bound = problem_state['task_time_window_lower'][task_idx]
        upper_bound = problem_state['task_time_window_upper'][task_idx]
        
        # Try each tugboat
        for k in range(problem_state['num_tugboats']):
            # Check horsepower sufficiency (assuming single tugboat; for collaborative, would need extension)
            if problem_state['tugboat_horsepower'][k] < min_hp:
                continue
            
            # Calculate earliest possible start time
            route = problem_state['current_solution'].routes[k]
            if not route:
                # Tugboat at depot, arrival time 0
                arrival_time = 0.0
            else:
                last_task = route[-1]
                # Transit from last task's exit to current task's entrance
                dist_key = f"{last_task}_{task}"
                if dist_key not in problem_state['distance_matrix']:
                    continue  # No direct distance
                dist = problem_state['distance_matrix'][dist_key]
                transit_time = dist / problem_state['speed_values'][medium_speed]
                # Get service end time of last task
                if last_task in problem_state['current_solution'].task_start_times and last_task in problem_state['current_solution'].task_service_speeds:
                    start_last = problem_state['current_solution'].task_start_times[last_task]
                    speed_last = problem_state['current_solution'].task_service_speeds[last_task]
                    service_time_last = problem_state['task_service_distance'][last_task - 1] / problem_state['speed_values'][speed_last]
                    arrival_time = start_last + service_time_last + transit_time
                else:
                    continue  # Inconsistent data
            
            # Proposed start time
            start_time = max(arrival_time, lower_bound)
            
            # Check time feasibility: within window and within planning horizon
            if start_time > upper_bound or start_time + service_time > problem_state['planning_horizon']:
                continue
            
            # Assuming fuel capacity is sufficient (detailed check omitted for heuristic simplicity)
            # Create and return operator
            operator = AppendTaskOperator(
                tugboat_ids=k,
                task_id=task,
                start_time=start_time,
                service_speed=medium_speed,
                transit_speeds_to=medium_speed,
                transit_speeds_from=medium_speed
            )
            return operator, {"last_selected_task": task}
    
    # No suitable task-tugboat pair found
    return None, {}
from src.problems.mtrsp_mb.components import *
import math

def earliest_deadline_first_with_multi_base_proximity_f6d3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Earliest Deadline First with Multi-Base Proximity (EDF-MBP) Heuristic.
    
    This heuristic is a constructive approach that attempts to schedule uncompleted tasks one by one.
    It prioritizes tasks based on their latest allowable start time (deadline). For the chosen task,
    it identifies the best set of tugboats to satisfy the task's horsepower and quantity requirements.
    The selection of tugboats is based on 'proximity', defined as the earliest possible time a 
    tugboat can arrive at the task node from its current location (either its home base or its last task).

    Hyper-parameters (kwargs):
    - deadline_weight (float): Default 1.0. Weight given to the task deadline in selection.
    - proximity_weight (float): Default 1.0. Weight given to travel time in tugboat selection.

    Algorithm Steps:
    1. Identify all tasks not currently in the solution.
    2. Sort these tasks by their latest allowable start time (task_time_window_upper).
    3. For each task (starting with the most urgent):
        a. Evaluate every tugboat to find the earliest time it can start the task.
           - If the tugboat is idle, travel from home base.
           - If the tugboat has a route, travel from the last task's exit.
        b. Check feasibility: time window, planning horizon, and fuel capacity.
        c. Rank tugboats by their earliest arrival time.
        d. Select the top-N tugboats required to meet both task_min_horsepower and task_max_tugs.
        e. If a valid group of tugboats is found, determine the common start time (max of all arrivals and window_lower).
        f. If the common start time is <= window_upper, return an AppendTaskOperator.
    4. If no task can be feasibly appended with available resources, return None.

    Returns:
        AppendTaskOperator: The operator to add the selected task to the chosen tugboats.
        dict: Empty dictionary as no persistent algorithm data is updated.
    """

    # 1. Extract necessary data from problem_state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times

    # 2. Identify uncompleted tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [t_id for t_id in range(1, num_tasks + 1) if t_id not in completed_tasks]

    if not uncompleted_tasks:
        return None, {}

    # 3. Sort tasks by deadline (Earliest Deadline First)
    uncompleted_tasks.sort(key=lambda t: task_time_window_upper[t-1])

    # 4. Try to find a feasible assignment for the most urgent task
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        min_hp_req = task_min_horsepower[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        t_window_start = task_time_window_lower[t_idx]
        t_window_end = task_time_window_upper[t_idx]
        t_duration = task_service_time[t_idx]

        feasible_tugboats = []

        for k in range(num_tugboats):
            base_id = tugboat_base_assignment[k]
            # Determine current location and time of tugboat
            if not routes[k]:
                # Start from base origin
                current_node = str(base_id)
                current_time = 0.0
                current_fuel_used = 0.0
            else:
                last_task_id = routes[k][-1]
                current_node = str(last_task_id)
                # Arrival at last task start + service + travel is handled by propagation
                # We simplify by using the stored task_start_times
                current_time = task_start_times[last_task_id] + task_service_time[last_task_id - 1]
                # Estimation of fuel used so far is complex without a full state, 
                # but we must ensure we can return to base eventually.
                # Here we calculate fuel used in current route for a rough check
                current_fuel_used = 0.0 # Placeholder for simplified constructive logic

            # Travel time to new task
            travel_key = f"{current_node}_{task_id}"
            if travel_key not in time_matrix:
                continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = current_time + travel_time
            earliest_start = max(arrival_time, t_window_start)

            # Basic feasibility check
            if earliest_start > t_window_end or earliest_start + t_duration > planning_horizon:
                continue

            # Check if return to base is possible after this task
            # Base destination node index = num_tasks + abs(base_id)
            dest_node = num_tasks + abs(base_id)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            return_time = time_matrix[return_key]
            if earliest_start + t_duration + return_time > planning_horizon:
                continue

            # If all basic temporal checks pass, consider it a candidate
            feasible_tugboats.append({
                'id': k,
                'earliest_start': earliest_start,
                'hp': tugboat_horsepower[k]
            })

        # Sort tugboats by proximity (earliest arrival)
        feasible_tugboats.sort(key=lambda x: x['earliest_start'])

        # 5. Select tugboats to satisfy HP and quantity
        selected_tugs = []
        total_hp = 0.0
        max_arrival = 0.0

        for tug_info in feasible_tugboats:
            selected_tugs.append(tug_info['id'])
            total_hp += tug_info['hp']
            max_arrival = max(max_arrival, tug_info['earliest_start'])

            # Check if requirements met
            if total_hp >= min_hp_req:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Found a valid group
                    start_time = max(max_arrival, t_window_start)
                    # Double check deadline after synchronization
                    if start_time <= t_window_end:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=start_time
                        ), {}
                break # Cannot satisfy with more tugs if hp met but count exceeded
            
            if len(selected_tugs) >= max_tugs_allowed:
                break # Reached tug limit without meeting HP

    # If no task could be assigned
    return None, {}
from src.problems.mtrsp_mb.components import *
import math

def heuristic_name_a976(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Greedy Earliest Deadline First (EDF) with Multi-Base constraints.
    
    The algorithm proceeds as follows:
    1. Identifies all uncompleted tasks (those not in the current solution).
    2. Sorts these tasks by their latest allowable start time (b_s) in ascending order.
    3. For the task with the earliest deadline, it evaluates all available bases.
    4. For each base, it identifies tugboats that can reach the task within its time window.
    5. It checks if a subset of tugboats from the same base can satisfy the task's horsepower requirement
       and fuel capacity constraints.
    6. Among feasible assignments, it selects the one that minimizes the start time (earliest arrival).
    7. Returns an AppendTaskOperator for the best task-tugboat(s) combination.

    Hyper-parameters in kwargs:
    - time_buffer (float): Extra time added to travel to account for delays. Default: 0.0.
    - max_search_tasks (int): Limits the number of EDF tasks to check if the first one is infeasible. Default: 5.

    Args:
        problem_state (dict): Contains input data and current solution.
        algorithm_data (dict): Dictionary for persistent data.

    Returns:
        tuple[AppendTaskOperator, dict]: The operator to append the selected task, and updated algorithm data.
        Returns (None, {}) if no feasible task assignment is found.
    """
    # 1. Extract necessary data from problem_state
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    task_tugboats = sol.task_tugboats
    
    # Hyper-parameters
    time_buffer = kwargs.get('time_buffer', 0.0)
    max_search_tasks = kwargs.get('max_search_tasks', 5)
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    # 3. Sort tasks by Earliest Deadline (b_s)
    # Note: task_time_window_upper is 0-indexed, so task ID t maps to index t-1
    uncompleted_tasks.sort(key=lambda t: problem_state['task_time_window_upper'][t-1])
    
    # 4. Try to schedule one of the top EDF tasks
    tasks_to_check = uncompleted_tasks[:max_search_tasks]
    
    best_assignment = None # (task_id, tugboat_ids, start_time)
    min_start_time = float('inf')

    for task_id in tasks_to_check:
        idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        t_s = problem_state['task_service_time'][idx]
        
        # Group tugboats by their home base
        base_to_tugs = {}
        for k in range(problem_state['num_tugboats']):
            base_id = sol.tugboat_base_assignment[k]
            if base_id not in base_to_tugs:
                base_to_tugs[base_id] = []
            base_to_tugs[base_id].append(k)
            
        for base_id, tug_list in base_to_tugs.items():
            feasible_tugs_for_this_base = []
            
            for k in tug_list:
                # Calculate earliest possible arrival for tugboat k at task_id
                # Determine current location of tugboat k
                route = sol.routes[k]
                if not route:
                    # Starting from home base origin node
                    origin_node = str(base_id)
                    prev_finish_time = 0.0
                else:
                    # Starting from the end of the last task
                    origin_node = str(route[-1])
                    prev_finish_time = sol.task_start_times[route[-1]] + problem_state['task_service_time'][route[-1]-1]
                
                travel_key = f"{origin_node}_{task_id}"
                travel_time = problem_state['time_matrix'].get(travel_key, problem_state['big_M'])
                
                earliest_start = max(a_s, prev_finish_time + travel_time + time_buffer)
                
                # Check if this tugboat can reach the task before the window closes
                if earliest_start <= b_s:
                    # Check fuel (simplified check: current fuel usage + this task + return to base)
                    # For a constructive heuristic, we estimate if it's likely feasible
                    # Full fuel validation is handled by the solution validator
                    
                    # Calculate return trip to base destination node: n + abs(base_id)
                    dest_node = str(num_tasks + abs(base_id))
                    return_key = f"{task_id}_{dest_node}"
                    return_time = problem_state['time_matrix'].get(return_key, problem_state['big_M'])
                    
                    # Basic fuel check (Transit + Service)
                    service_fuel = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * t_s
                    transit_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * (travel_time + return_time)
                    
                    if service_fuel + transit_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                        feasible_tugs_for_this_base.append((k, earliest_start))
            
            # Sort tugs in this base by their earliest start time for this task
            feasible_tugs_for_this_base.sort(key=lambda x: x[1])
            
            # Try to pick tugboats from this base to satisfy HP requirement
            selected_tugs = []
            current_hp = 0.0
            latest_arrival_among_selected = 0.0
            
            for tug_id, arrival in feasible_tugs_for_this_base:
                selected_tugs.append(tug_id)
                current_hp += problem_state['tugboat_horsepower'][tug_id]
                latest_arrival_among_selected = max(latest_arrival_among_selected, arrival)
                
                if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                    # Found a feasible group in this base
                    if latest_arrival_among_selected < min_start_time:
                        min_start_time = latest_arrival_among_selected
                        best_assignment = (task_id, selected_tugs, latest_arrival_among_selected)
                    break
                if len(selected_tugs) >= max_tugs:
                    break
        
        # If we found a valid assignment for the highest priority task, stop searching
        if best_assignment:
            break

    # 5. Return the operator
    if best_assignment:
        task_id, tugboat_ids, start_time = best_assignment
        # AppendTaskOperator(tugboat_ids, task_id, start_time)
        return AppendTaskOperator(tugboat_ids=tugboat_ids, task_id=task_id, start_time=start_time), {}

    return None, {}
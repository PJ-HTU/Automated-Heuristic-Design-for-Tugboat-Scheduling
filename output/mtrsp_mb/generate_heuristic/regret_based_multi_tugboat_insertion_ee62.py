from src.problems.mtrsp_mb.components import *
import math

def regret_based_multi_tugboat_insertion_ee62(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Regret-Based Multi-Tugboat Insertion Heuristic for MTRSP-MB.
    
    This heuristic identifies uncompleted tasks and calculates the 'regret' value for each. 
    Regret is defined as the difference between the cost of the best feasible insertion 
    and the second-best feasible insertion. The task with the highest regret is selected 
    for insertion to prevent it from becoming infeasible later.

    Hyper-parameters in kwargs:
        - regret_k (int): The k-th best option to compare against for regret calculation (default: 2).
        - time_buffer (float): Extra time added to travel to ensure robustness (default: 0.0).

    Args:
        problem_state (dict): Contains Input Data and Current Solution.
            Required keys: num_tasks, num_tugboats, task_min_horsepower, task_max_tugs,
            task_time_window_lower/upper, task_service_time, tugboat_horsepower,
            tugboat_fuel_capacity, tugboat_alpha, tugboat_beta, tugboat_base_assignment,
            time_matrix, current_solution.
        algorithm_data (dict): Dictionary for persistent data (unused here).

    Returns:
        AppendTaskOperator: The operator to append the highest-regret task to the best tugboat(s).
        dict: Empty dictionary for updated algorithm data.

    Workflow:
    1. Identify all tasks not currently in the solution.
    2. For each uncompleted task, find all feasible "append" options.
       - A feasible option is a set of tugboats from the same base that meet horsepower and time constraints.
    3. Calculate the incremental fuel cost for each feasible option.
    4. Compute regret: Cost(k-th best option) - Cost(best option).
    5. Return the AppendTaskOperator for the task with the maximum regret.
    6. If no feasible insertions exist for any task, return None.
    """
    # 1. Extract parameters and hyper-parameters
    regret_k = kwargs.get('regret_k', 2)
    time_buffer = kwargs.get('time_buffer', 0.0)
    
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Identify uncompleted tasks (1-indexed)
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    task_regrets = []

    # 2. Evaluate each uncompleted task
    for task_id in uncompleted_tasks:
        feasible_base_options = [] # List of (cost, tugboat_ids, start_time)
        
        # We group tugboats by base because collaborative tasks usually use tugboats from the same base
        # for coordination and base capacity reasons.
        bases = {}
        for k in range(num_tugboats):
            base_id = sol.tugboat_base_assignment[k]
            if base_id not in bases: bases[base_id] = []
            bases[base_id].append(k)
            
        for base_id, tugs_in_base in bases.items():
            # For each tugboat in this base, check if it can reach the task
            eligible_tugs = []
            for k in tugs_in_base:
                route = sol.routes[k]
                # Determine current location and time
                if not route:
                    # Starting from base origin
                    origin_node = str(base_id)
                    arrival_at_entrance_time = time_matrix.get(f"{origin_node}_{task_id}", 0) + time_buffer
                    current_fuel_used = 0
                else:
                    last_task = route[-1]
                    last_start = sol.task_start_times[last_task]
                    last_duration = problem_state['task_service_time'][last_task-1]
                    arrival_at_entrance_time = last_start + last_duration + time_matrix.get(f"{last_task}_{task_id}", 0) + time_buffer
                    # We approximate fuel feasibility by checking if the tugboat has been used heavily
                    # In a constructive heuristic, we check simple reachability
                    current_fuel_used = 0 # Simplified for selection logic
                
                # Check time window
                earliest_start = max(arrival_at_entrance_time, problem_state['task_time_window_lower'][task_id-1])
                if earliest_start <= problem_state['task_time_window_upper'][task_id-1]:
                    # Check if return to base is possible within planning horizon
                    dest_node = str(num_tasks + abs(base_id))
                    return_time = earliest_start + problem_state['task_service_time'][task_id-1] + time_matrix.get(f"{task_id}_{dest_node}", 0)
                    if return_time <= problem_state['planning_horizon']:
                        # Calculate incremental fuel cost for this tugboat
                        hp = problem_state['tugboat_horsepower'][k]
                        # Travel cost
                        if not route:
                            dist_cost = time_matrix.get(f"{base_id}_{task_id}", 0) * problem_state['tugboat_beta'][k] * hp
                        else:
                            dist_cost = time_matrix.get(f"{route[-1]}_{task_id}", 0) * problem_state['tugboat_beta'][k] * hp
                        # Service cost
                        serv_cost = problem_state['task_service_time'][task_id-1] * problem_state['tugboat_alpha'][k] * hp
                        eligible_tugs.append({'id': k, 'cost': dist_cost + serv_cost, 'ready_time': earliest_start})

            # Try to satisfy HP requirement using best tugboats from this base
            if eligible_tugs:
                eligible_tugs.sort(key=lambda x: x['cost'])
                selected_tugs = []
                total_hp = 0
                max_ready_time = 0
                total_cost = 0
                
                for tug_info in eligible_tugs:
                    selected_tugs.append(tug_info['id'])
                    total_hp += problem_state['tugboat_horsepower'][tug_info['id']]
                    max_ready_time = max(max_ready_time, tug_info['ready_time'])
                    total_cost += tug_info['cost']
                    
                    if total_hp >= problem_state['task_min_horsepower'][task_id-1] and len(selected_tugs) <= problem_state['task_max_tugs'][task_id-1]:
                        # Valid combination found for this base
                        feasible_base_options.append((total_cost, list(selected_tugs), max_ready_time))
                        break

        # 3. Calculate Regret for this task
        if not feasible_base_options:
            continue
            
        feasible_base_options.sort(key=lambda x: x[0]) # Sort by cost
        
        best_cost = feasible_base_options[0][0]
        if len(feasible_base_options) >= regret_k:
            k_th_cost = feasible_base_options[regret_k-1][0]
        else:
            # If fewer than k options, use a penalty proportional to the penalty weight
            k_th_cost = best_cost + problem_state['penalty_weight'] * 0.1
            
        regret_val = k_th_cost - best_cost
        task_regrets.append({
            'task_id': task_id,
            'regret': regret_val,
            'best_tugs': feasible_base_options[0][1],
            'start_time': feasible_base_options[0][2]
        })

    # 4. Return operator for task with maximum regret
    if not task_regrets:
        return None, {}
        
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_choice = task_regrets[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_choice['best_tugs'],
        task_id=best_choice['task_id'],
        start_time=best_choice['start_time']
    ), {}
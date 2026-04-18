from src.problems.mtrsp.components import *

def greedy_fuel_efficiency_dd9c(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """Greedy fuel efficiency heuristic for MTRSP.
    
    This heuristic constructs a solution by iteratively selecting unassigned tasks based on
    their fuel efficiency ratio (minimum horsepower requirement divided by service duration).
    Tasks with higher ratios are prioritized as they require more power per unit time.
    For each selected task, tugboats are chosen based on their horsepower-to-fuel-consumption
    efficiency, and the task is appended to their routes if fuel and time constraints are satisfied.
    
    Algorithm workflow:
    1. Identify all unassigned tasks from the current solution
    2. Calculate fuel efficiency ratio for each unassigned task: min_horsepower / service_duration
    3. Select the task with the best (highest) fuel efficiency ratio
    4. Rank tugboats by their efficiency: horsepower / (alpha + beta)
    5. Greedily select minimum tugboats needed to meet horsepower requirement
    6. Calculate earliest feasible start time considering:
       - Task's time window lower bound
       - Travel time from depot or last task in each tugboat's route
       - Completion time of previous tasks
    7. Verify fuel feasibility for all selected tugboats
    8. Verify time window feasibility (start time <= upper bound)
    9. If feasible, return AppendTaskOperator; otherwise try next best task
    10. Return None if no feasible task can be added
    
    Args:
        problem_state (dict): The dictionary contains the problem state. In this algorithm, the following items are necessary:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - task_max_tugs (list[int]): Maximum tugboats allowed per task
            - task_min_horsepower (list[float]): Minimum horsepower required for each task
            - task_time_window_lower (list[float]): Earliest start time for each task
            - task_time_window_upper (list[float]): Latest start time for each task
            - task_service_time (list[float]): Service duration for each task
            - tugboat_horsepower (list[float]): Horsepower of each tugboat
            - tugboat_fuel_capacity (list[float]): Fuel capacity of each tugboat
            - tugboat_alpha (list[float]): Service fuel consumption rate
            - tugboat_beta (list[float]): Travel fuel consumption rate
            - time_matrix (dict[str, float]): Travel times between nodes
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current partial solution
        algorithm_data (dict): Not used by this algorithm (stateless greedy heuristic).
        **kwargs: Hyper-parameters for this algorithm:
            - efficiency_weight (float, default=1.0): Weight for fuel efficiency ratio calculation.
              Higher values prioritize high-horsepower tasks more aggressively.
            - allow_collaboration (bool, default=True): Whether to allow multiple tugboats per task.
              If False, only single-tugboat assignments are considered.
    
    Returns:
        AppendTaskOperator: Operator to append the selected task to chosen tugboats' routes,
                           or None if no feasible task assignment exists.
        dict: Empty dictionary (this algorithm maintains no state).
    
    The algorithm returns None when:
    - All tasks are already assigned
    - No unassigned task can be feasibly added due to:
      * Insufficient tugboat horsepower available
      * Time window violations
      * Fuel capacity constraints
      * Planning horizon exceeded
    """
    # Extract hyper-parameters with default values
    efficiency_weight = kwargs.get('efficiency_weight', 1.0)
    allow_collaboration = kwargs.get('allow_collaboration', True)
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    # Identify unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    # If no unassigned tasks, return None
    if not unassigned_tasks:
        return None, {}
    
    # Calculate fuel efficiency ratio for each unassigned task
    # Higher ratio means more horsepower needed per unit time (prioritize these)
    task_efficiency = []
    for task_id in unassigned_tasks:
        task_idx = task_id - 1
        if task_service_time[task_idx] > 0:
            efficiency_ratio = (task_min_horsepower[task_idx] ** efficiency_weight) / task_service_time[task_idx]
            task_efficiency.append((efficiency_ratio, task_id))
    
    # If no valid tasks, return None
    if not task_efficiency:
        return None, {}
    
    # Sort tasks by efficiency ratio (descending - highest efficiency first)
    task_efficiency.sort(reverse=True)
    
    # Calculate tugboat efficiency: horsepower / average_fuel_consumption_rate
    tugboat_efficiency = []
    for k in range(num_tugboats):
        avg_fuel_rate = (tugboat_alpha[k] + tugboat_beta[k]) / 2.0
        if avg_fuel_rate > 0:
            efficiency = tugboat_horsepower[k] / avg_fuel_rate
            tugboat_efficiency.append((efficiency, k))
    
    # Sort tugboats by efficiency (descending - most efficient first)
    tugboat_efficiency.sort(reverse=True)
    
    # Try to assign tasks in order of fuel efficiency
    for _, task_id in task_efficiency:
        task_idx = task_id - 1
        required_hp = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        service_time = task_service_time[task_idx]
        tw_lower = task_time_window_lower[task_idx]
        tw_upper = task_time_window_upper[task_idx]
        
        # Select tugboats to meet horsepower requirement
        selected_tugboats = []
        total_hp = 0.0
        
        for _, tugboat_id in tugboat_efficiency:
            if total_hp >= required_hp:
                break
            if not allow_collaboration and len(selected_tugboats) >= 1:
                break
            if len(selected_tugboats) >= max_tugs:
                break
            
            selected_tugboats.append(tugboat_id)
            total_hp += tugboat_horsepower[tugboat_id]
        
        # Check if horsepower requirement is met
        if total_hp < required_hp:
            continue
        
        # Calculate earliest feasible start time for this task
        earliest_start = tw_lower
        
        for tugboat_id in selected_tugboats:
            route = current_solution.routes[tugboat_id]
            
            if len(route) == 0:
                # Tugboat starts from depot
                travel_time = time_matrix.get(f'0_{task_id}', 0.0)
                tugboat_earliest = travel_time
            else:
                # Tugboat comes from last task in route
                last_task = route[-1]
                last_task_start = current_solution.task_start_times.get(last_task, 0.0)
                last_task_idx = last_task - 1
                last_service_time = task_service_time[last_task_idx]
                travel_time = time_matrix.get(f'{last_task}_{task_id}', 0.0)
                tugboat_earliest = last_task_start + last_service_time + travel_time
            
            earliest_start = max(earliest_start, tugboat_earliest)
        
        # Check time window feasibility
        if earliest_start > tw_upper:
            continue
        
        # Check planning horizon feasibility
        if earliest_start + service_time > planning_horizon:
            continue
        
        # Check fuel feasibility for all selected tugboats
        all_feasible = True
        
        for tugboat_id in selected_tugboats:
            route = current_solution.routes[tugboat_id]
            
            # Calculate fuel consumption for this tugboat
            service_fuel = tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * service_time
            
            # Calculate travel fuel
            if len(route) == 0:
                travel_time = time_matrix.get(f'0_{task_id}', 0.0)
            else:
                last_task = route[-1]
                travel_time = time_matrix.get(f'{last_task}_{task_id}', 0.0)
            
            travel_fuel = tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * travel_time
            
            # Calculate return fuel (from task to depot)
            return_travel_time = time_matrix.get(f'{task_id}_{num_tasks + 1}', 0.0)
            return_fuel = tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * return_travel_time
            
            # Calculate existing fuel consumption
            existing_fuel = 0.0
            
            for i, t in enumerate(route):
                t_idx = t - 1
                # Service fuel
                existing_fuel += tugboat_alpha[tugboat_id] * tugboat_horsepower[tugboat_id] * task_service_time[t_idx]
                
                # Travel fuel
                if i == 0:
                    prev_node = 0
                else:
                    prev_node = route[i - 1]
                travel_t = time_matrix.get(f'{prev_node}_{t}', 0.0)
                existing_fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * travel_t
            
            # Add initial travel from depot if route is not empty
            if len(route) > 0:
                first_task = route[0]
                initial_travel = time_matrix.get(f'0_{first_task}', 0.0)
                existing_fuel += tugboat_beta[tugboat_id] * tugboat_horsepower[tugboat_id] * initial_travel
            
            # Total fuel needed
            total_fuel = existing_fuel + service_fuel + travel_fuel + return_fuel
            
            if total_fuel > tugboat_fuel_capacity[tugboat_id]:
                all_feasible = False
                break
        
        # If all constraints satisfied, return the operator
        if all_feasible:
            return AppendTaskOperator(tugboat_ids=selected_tugboats, task_id=task_id, start_time=earliest_start), {}
    
    # No feasible task found
    return None, {}
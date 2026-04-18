from src.problems.mtrsp_vs.components import *
from itertools import combinations

def fuel_aware_greedy_62d0(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """Fuel-aware greedy heuristic for MTRSP-VS.
    
    This algorithm selects the next task-tugboat-speed combination that minimizes
    fuel consumption per unit of service distance while meeting all constraints.
    
    Algorithm Workflow:
    1. Get all unassigned tasks from the current solution
    2. For each unassigned task, enumerate all feasible tugboat combinations
       that satisfy horsepower requirements
    3. For each feasible combination, evaluate all speed level combinations
       (transit and service speeds)
    4. Compute fuel efficiency = total_fuel / service_distance for each option
    5. Filter options by time window feasibility and fuel capacity threshold
    6. Select the option with minimum fuel efficiency (best fuel per distance)
    7. Return an AppendTaskOperator to add the selected task
    
    Speed Selection Strategy:
    - Prefers slow speeds when time permits (lower fuel consumption)
    - Uses medium speeds as baseline
    - Uses fast speeds only when necessary to meet deadlines
    
    Circumstances when None is returned:
    - No unassigned tasks remain
    - No feasible task-tugboat-speed combination exists that satisfies:
      * Horsepower requirements
      * Time window constraints
      * Fuel capacity threshold (default 85%)
    
    Args:
        problem_state (dict): Problem state containing:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - num_speed_levels (int): Number of speed levels (typically 3)
            - task_max_tugs (list[int]): Max tugboats per task
            - task_min_horsepower (list[float]): Min horsepower required per task
            - task_time_window_lower (list[float]): Earliest start times
            - task_time_window_upper (list[float]): Latest start times
            - task_service_distance (list[float]): Service distances
            - tugboat_horsepower (list[float]): Horsepower per tugboat
            - tugboat_fuel_capacity (list[float]): Fuel capacity per tugboat
            - speed_values (list[float]): Speed values per level
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current solution
            - get_unassigned_tasks (callable): Get unassigned task IDs
            - get_tugboat_state (callable): Get tugboat state
            - compute_arrival_time (callable): Compute arrival time
            - calculate_fuel_consumption (callable): Calculate fuel consumption
            
        algorithm_data (dict): Not used by this algorithm.
        
        **kwargs: Hyper-parameters:
            - fuel_capacity_threshold (float): Maximum fraction of fuel capacity
              to use before skipping assignment. Default: 0.85
            - prefer_slow_slack (float): Time slack (hours) above which slow
              speed is preferred. Default: 1.0
            - prefer_medium_slack (float): Time slack (hours) above which medium
              speed is preferred over fast. Default: 0.3
    
    Returns:
        AppendTaskOperator: Operator to append the best task to tugboat route(s),
                           or None if no feasible assignment exists.
        dict: Empty dictionary (no algorithm data updates).
    """
    
    # Extract hyper-parameters with defaults
    fuel_capacity_threshold = kwargs.get('fuel_capacity_threshold', 0.85)
    prefer_slow_slack = kwargs.get('prefer_slow_slack', 1.0)
    prefer_medium_slack = kwargs.get('prefer_medium_slack', 0.3)
    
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
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    # Extract helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    calculate_fuel_consumption = problem_state['calculate_fuel_consumption']
    
    # Get unassigned tasks
    unassigned_tasks = get_unassigned_tasks(current_solution)
    
    # If no unassigned tasks, return None
    if not unassigned_tasks:
        return None, {}
    
    # Get current state of all tugboats
    tugboat_states = []
    for k in range(num_tugboats):
        state = get_tugboat_state(k, current_solution)
        tugboat_states.append(state)
    
    # Store all feasible candidates
    candidates = []
    
    # Evaluate each unassigned task
    for task_id in unassigned_tasks:
        # Task parameters (0-indexed in lists, 1-indexed task_id)
        task_idx = task_id - 1
        max_tugs = task_max_tugs[task_idx]
        min_hp = task_min_horsepower[task_idx]
        tw_lower = task_time_window_lower[task_idx]
        tw_upper = task_time_window_upper[task_idx]
        service_dist = task_service_distance[task_idx]
        
        # Generate all feasible tugboat combinations (1 to max_tugs tugboats)
        all_tugboat_ids = list(range(num_tugboats))
        
        for num_tugs in range(1, max_tugs + 1):
            for tugboat_combo in combinations(all_tugboat_ids, num_tugs):
                tugboat_ids = list(tugboat_combo)
                
                # Check horsepower requirement
                total_hp = sum(tugboat_horsepower[k] for k in tugboat_ids)
                if total_hp < min_hp:
                    continue
                
                # Evaluate all speed combinations
                for transit_speed in range(num_speed_levels):
                    for service_speed in range(num_speed_levels):
                        # Compute arrival times for all tugboats in this combination
                        arrival_times = []
                        
                        for k in tugboat_ids:
                            arrival = compute_arrival_time(k, task_id, transit_speed, current_solution)
                            arrival_times.append(arrival)
                        
                        if not arrival_times:
                            continue
                        
                        # All tugboats must arrive before service can start
                        latest_arrival = max(arrival_times)
                        
                        # Cannot meet time window
                        if latest_arrival > tw_upper:
                            continue
                        
                        # Start time is max of latest arrival and time window lower bound
                        start_time = max(latest_arrival, tw_lower)
                        
                        # Check if start time is within time window
                        if start_time > tw_upper:
                            continue
                        
                        # Compute service time based on service speed
                        service_time = service_dist / speed_values[service_speed]
                        
                        # Check if service completes within planning horizon
                        if start_time + service_time > planning_horizon:
                            continue
                        
                        # Calculate fuel consumption for each tugboat
                        total_fuel = 0.0
                        fuel_feasible = True
                        
                        for k in tugboat_ids:
                            state = tugboat_states[k]
                            from_node = state['current_location']
                            fuel_used = state['fuel_used']
                            fuel_capacity = tugboat_fuel_capacity[k]
                            
                            # Calculate fuel for this assignment
                            fuel_info = calculate_fuel_consumption(
                                k, from_node, task_id, 
                                transit_speed, service_speed, 
                                include_return=True
                            )
                            
                            assignment_fuel = fuel_info['total_fuel']
                            total_fuel += fuel_info['transit_fuel'] + fuel_info['service_fuel']
                            
                            # Check fuel capacity threshold
                            projected_fuel = fuel_used + assignment_fuel
                            if projected_fuel > fuel_capacity * fuel_capacity_threshold:
                                fuel_feasible = False
                                break
                        
                        if not fuel_feasible:
                            continue
                        
                        # Compute fuel efficiency (fuel per unit service distance)
                        if service_dist > 0:
                            fuel_efficiency = total_fuel / service_dist
                        else:
                            fuel_efficiency = total_fuel
                        
                        # Apply speed preference adjustments
                        time_slack = tw_upper - latest_arrival
                        
                        # Penalize faster speeds if there's enough slack for slower ones
                        speed_penalty = 0.0
                        if time_slack >= prefer_slow_slack and transit_speed > 0:
                            speed_penalty += 0.01 * transit_speed
                        elif time_slack >= prefer_medium_slack and transit_speed > 1:
                            speed_penalty += 0.005
                        
                        adjusted_efficiency = fuel_efficiency + speed_penalty
                        
                        # Determine return speed (use same as transit by default)
                        transit_speeds_from = [transit_speed] * len(tugboat_ids)
                        transit_speeds_to = [transit_speed] * len(tugboat_ids)
                        
                        # Store candidate
                        candidates.append((
                            adjusted_efficiency,
                            task_id,
                            tugboat_ids,
                            start_time,
                            service_speed,
                            transit_speeds_to,
                            transit_speeds_from
                        ))
    
    # If no feasible candidates, return None
    if not candidates:
        return None, {}
    
    # Select the candidate with minimum fuel efficiency (best fuel per distance)
    best_candidate = min(candidates, key=lambda x: x[0])
    
    _, task_id, tugboat_ids, start_time, service_speed, transit_speeds_to, transit_speeds_from = best_candidate
    
    # Create and return the AppendTaskOperator
    if len(tugboat_ids) == 1:
        # Single tugboat case
        operator = AppendTaskOperator(
            tugboat_ids=tugboat_ids[0],
            task_id=task_id,
            start_time=start_time,
            service_speed=service_speed,
            transit_speeds_to=transit_speeds_to[0],
            transit_speeds_from=transit_speeds_from[0]
        )
    else:
        # Multi-tugboat (collaborative) case
        operator = AppendTaskOperator(
            tugboat_ids=tugboat_ids,
            task_id=task_id,
            start_time=start_time,
            service_speed=service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=transit_speeds_from
        )
    
    return operator, {}
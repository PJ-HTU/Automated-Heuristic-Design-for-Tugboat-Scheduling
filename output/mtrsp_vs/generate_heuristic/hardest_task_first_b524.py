from src.problems.mtrsp_vs.components import *
from itertools import combinations

def hardest_task_first_b524(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """Hardest Task First Heuristic for MTRSP-VS.
    
    This heuristic prioritizes difficult tasks to ensure they are handled while resources
    are plentiful. Difficulty is measured by a composite score considering:
    - Horsepower requirement relative to average tugboat horsepower
    - Time window tightness (inverse of window width)
    - Service distance relative to average service distance
    
    Algorithm Steps:
    1. Get all unassigned tasks and compute difficulty scores
    2. Sort tasks by difficulty in descending order
    3. For the most difficult unassigned task, find all feasible tugboat combinations
    4. Select the combination that maximizes residual capacity (fuel and time)
    5. Use fast transit speed (level 2) to reach difficult tasks quickly
    6. Use medium service speed (level 1) by default
    7. Return an AppendTaskOperator to add the task to selected tugboat(s)
    
    Hyper-parameters in kwargs:
        - hp_weight (float): Weight for horsepower component. Default: 1.0
        - tw_weight (float): Weight for time window component. Default: 1.0
        - dist_weight (float): Weight for service distance component. Default: 1.0
        - default_transit_speed (int): Transit speed level (0=slow, 1=medium, 2=fast). Default: 2
        - default_service_speed (int): Service speed level. Default: 1
        - fuel_safety_margin (float): Safety margin for fuel capacity (0-1). Default: 0.95
    
    Returns None when:
        - No unassigned tasks remain
        - No feasible tugboat combination exists for any remaining task
    
    Args:
        problem_state (dict): Problem state with task/tugboat data and helper functions
        algorithm_data (dict): Not used by this algorithm
        
    Returns:
        AppendTaskOperator or None: Operator to append the selected task
        dict: Empty dictionary (no algorithm data updates)
    """
    hp_weight = kwargs.get('hp_weight', 1.0)
    tw_weight = kwargs.get('tw_weight', 1.0)
    dist_weight = kwargs.get('dist_weight', 1.0)
    default_transit_speed = kwargs.get('default_transit_speed', 2)
    default_service_speed = kwargs.get('default_service_speed', 1)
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
    speed_values = problem_state['speed_values']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    calculate_fuel_consumption = problem_state['calculate_fuel_consumption']
    
    unassigned_tasks = get_unassigned_tasks(current_solution)
    
    if not unassigned_tasks:
        return None, {}
    
    avg_tugboat_hp = sum(tugboat_horsepower) / num_tugboats if num_tugboats > 0 else 1.0
    avg_service_dist = sum(task_service_distance) / num_tasks if num_tasks > 0 else 1.0
    
    task_difficulty = {}
    for task_id in unassigned_tasks:
        idx = task_id - 1
        hp_comp = task_min_horsepower[idx] / avg_tugboat_hp if avg_tugboat_hp > 0 else 0
        tw_width = task_time_window_upper[idx] - task_time_window_lower[idx]
        tw_comp = 1.0 / tw_width if tw_width > 0 else 10.0
        dist_comp = task_service_distance[idx] / avg_service_dist if avg_service_dist > 0 else 0
        task_difficulty[task_id] = hp_weight * hp_comp + tw_weight * tw_comp + dist_weight * dist_comp
    
    sorted_tasks = sorted(unassigned_tasks, key=lambda t: task_difficulty[t], reverse=True)
    
    for task_id in sorted_tasks:
        idx = task_id - 1
        min_hp_required = task_min_horsepower[idx]
        max_tugs = task_max_tugs[idx]
        tw_lower = task_time_window_lower[idx]
        tw_upper = task_time_window_upper[idx]
        service_dist = task_service_distance[idx]
        service_time = service_dist / speed_values[default_service_speed]
        
        best_assignment = None
        best_residual = -float('inf')
        
        for num_tugs in range(1, min(max_tugs, num_tugboats) + 1):
            for tugboat_combo in combinations(range(num_tugboats), num_tugs):
                tugboat_list = list(tugboat_combo)
                total_hp = sum(tugboat_horsepower[k] for k in tugboat_list)
                if total_hp < min_hp_required:
                    continue
                
                feasible = True
                arrival_times = []
                remaining_fuels = []
                
                for k in tugboat_list:
                    tug_state = get_tugboat_state(k, current_solution)
                    current_loc = tug_state['current_location']
                    fuel_used = tug_state['fuel_used']
                    
                    arrival = compute_arrival_time(k, task_id, default_transit_speed, current_solution)
                    if arrival > tw_upper:
                        feasible = False
                        break
                    arrival_times.append(arrival)
                    
                    from_node = current_loc if current_loc != -1 else -1
                    fuel_info = calculate_fuel_consumption(k, from_node, task_id, default_transit_speed, default_service_speed, True)
                    total_fuel = fuel_used + fuel_info['total_fuel']
                    max_fuel = tugboat_fuel_capacity[k] * fuel_safety_margin
                    if total_fuel > max_fuel:
                        feasible = False
                        break
                    remaining_fuels.append(max_fuel - total_fuel)
                
                if not feasible:
                    continue
                
                latest_arrival = max(arrival_times)
                if latest_arrival > tw_upper:
                    continue
                
                actual_start = max(latest_arrival, tw_lower)
                if actual_start + service_time > planning_horizon:
                    continue
                
                max_cap = max(tugboat_fuel_capacity) if tugboat_fuel_capacity else 1.0
                fuel_ratio = sum(remaining_fuels) / (len(remaining_fuels) * max_cap) if remaining_fuels else 0
                time_ratio = (planning_horizon - actual_start - service_time) / planning_horizon
                residual = fuel_ratio + time_ratio
                
                if residual > best_residual:
                    best_residual = residual
                    best_assignment = {
                        'tugboats': tugboat_list,
                        'task': task_id,
                        'start': actual_start
                    }
        
        if best_assignment is not None:
            tugs = best_assignment['tugboats']
            tid = best_assignment['task']
            start = best_assignment['start']
            
            if len(tugs) == 1:
                return AppendTaskOperator(
                    tugboat_ids=tugs[0],
                    task_id=tid,
                    start_time=start,
                    service_speed=default_service_speed,
                    transit_speeds_to=default_transit_speed,
                    transit_speeds_from=default_service_speed
                ), {}
            else:
                return AppendTaskOperator(
                    tugboat_ids=tugs,
                    task_id=tid,
                    start_time=start,
                    service_speed=default_service_speed,
                    transit_speeds_to=[default_transit_speed] * len(tugs),
                    transit_speeds_from=[default_service_speed] * len(tugs)
                ), {}
    
    return None, {}
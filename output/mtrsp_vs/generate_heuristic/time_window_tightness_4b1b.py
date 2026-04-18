from src.problems.mtrsp_vs.components import *
from typing import Union

def time_window_tightness_4b1b(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, None], dict]:
    """Time Window Tightness Heuristic for MTRSP-VS.
    
    This heuristic prioritizes tasks with tighter (narrower) time windows first,
    as they have less scheduling flexibility. It assigns tugboats based on earliest
    availability that can reach the task within its time window.
    
    Algorithm Flow:
    1. Identify all unassigned tasks from the current solution
    2. Calculate time window tightness (upper - lower) for each unassigned task
    3. Sort unassigned tasks by tightness in ascending order (tightest first)
    4. For the tightest unassigned task, find tugboat(s) that can serve it feasibly
    5. Return an AppendTaskOperator to add the task to the selected tugboat(s)
    
    Speed Selection: Fast transit (index 2), Medium service (index 1)
    
    Returns None when: No unassigned tasks remain or no feasible assignment exists.
    
    Args:
        problem_state (dict): Problem state with task/tugboat parameters and current_solution.
        algorithm_data (dict): Not used by this algorithm.
        **kwargs: transit_speed_level (int, default=2), service_speed_level (int, default=1),
                  fuel_safety_margin (float, default=0.05)
    
    Returns:
        AppendTaskOperator or None, and empty dict.
    """
    transit_speed_level = kwargs.get('transit_speed_level', 2)
    service_speed_level = kwargs.get('service_speed_level', 1)
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.05)
    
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
    
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times
    task_service_speeds = current_solution.task_service_speeds
    transit_speeds = current_solution.transit_speeds
    
    assigned_tasks = set(task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, {}
    
    task_tightness = []
    for task_id in unassigned_tasks:
        idx = task_id - 1
        tightness = task_time_window_upper[idx] - task_time_window_lower[idx]
        task_tightness.append((task_id, tightness))
    task_tightness.sort(key=lambda x: x[1])
    
    def get_tugboat_state(tugboat_id):
        route = routes[tugboat_id]
        if not route:
            return -1, 0.0, 0.0
        last_task = route[-1]
        last_task_idx = last_task - 1
        start_time = task_start_times[last_task]
        svc_speed = task_service_speeds[last_task]
        service_duration = task_service_distance[last_task_idx] / speed_values[svc_speed]
        available_time = start_time + service_duration
        fuel_used = 0.0
        hp = tugboat_horsepower[tugboat_id]
        alpha = tugboat_alpha[tugboat_id]
        beta = tugboat_beta[tugboat_id]
        prev_node = -1
        for task in route:
            task_idx = task - 1
            dist_key = f'0_{task}' if prev_node == -1 else f'{prev_node}_{task}'
            transit_dist = distance_matrix.get(dist_key, 0.0)
            t_spd_idx = transit_speeds.get((tugboat_id, prev_node, task), 1)
            transit_time = transit_dist / speed_values[t_spd_idx]
            rho_t = speed_power_coefficients[t_spd_idx]
            fuel_used += beta * rho_t * hp * transit_time
            s_spd_idx = task_service_speeds[task]
            svc_dist = task_service_distance[task_idx]
            svc_time = svc_dist / speed_values[s_spd_idx]
            rho_s = speed_power_coefficients[s_spd_idx]
            fuel_used += alpha * rho_s * hp * svc_time
            prev_node = task
        return last_task, available_time, fuel_used
    
    def calc_fuel_needed(tug_id, from_node, to_task, t_spd, s_spd):
        task_idx = to_task - 1
        hp = tugboat_horsepower[tug_id]
        alpha = tugboat_alpha[tug_id]
        beta = tugboat_beta[tug_id]
        dist_key = f'0_{to_task}' if from_node == -1 else f'{from_node}_{to_task}'
        transit_dist = distance_matrix.get(dist_key, 0.0)
        rho_t = speed_power_coefficients[t_spd]
        transit_fuel = beta * rho_t * hp * (transit_dist / speed_values[t_spd])
        svc_dist = task_service_distance[task_idx]
        rho_s = speed_power_coefficients[s_spd]
        service_fuel = alpha * rho_s * hp * (svc_dist / speed_values[s_spd])
        depot_key = f'{to_task}_{num_tasks + 1}'
        depot_dist = distance_matrix.get(depot_key, 0.0)
        return_fuel = beta * rho_t * hp * (depot_dist / speed_values[t_spd])
        return transit_fuel + service_fuel + return_fuel
    
    def calc_arrival(avail_time, from_node, to_task, t_spd):
        dist_key = f'0_{to_task}' if from_node == -1 else f'{from_node}_{to_task}'
        transit_dist = distance_matrix.get(dist_key, 0.0)
        return avail_time + transit_dist / speed_values[t_spd]
    
    for task_id, _ in task_tightness:
        task_idx = task_id - 1
        min_hp = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        t_lower = task_time_window_lower[task_idx]
        t_upper = task_time_window_upper[task_idx]
        svc_dur = task_service_distance[task_idx] / speed_values[service_speed_level]
        
        feasible = []
        for tug_id in range(num_tugboats):
            pos, avail_time, fuel_used = get_tugboat_state(tug_id)
            arrival = calc_arrival(avail_time, pos, task_id, transit_speed_level)
            if arrival > t_upper:
                continue
            fuel_needed = calc_fuel_needed(tug_id, pos, task_id, transit_speed_level, service_speed_level)
            avail_fuel = tugboat_fuel_capacity[tug_id] * (1 - fuel_safety_margin) - fuel_used
            if fuel_needed > avail_fuel:
                continue
            start_t = max(arrival, t_lower)
            if start_t + svc_dur > planning_horizon:
                continue
            feasible.append({'id': tug_id, 'pos': pos, 'arrival': arrival, 'hp': tugboat_horsepower[tug_id]})
        
        if not feasible:
            continue
        
        feasible.sort(key=lambda x: x['arrival'])
        
        selected = []
        total_hp = 0.0
        latest_arrival = 0.0
        for tug in feasible:
            if len(selected) >= max_tugs:
                break
            selected.append(tug)
            total_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival'])
            if total_hp >= min_hp:
                break
        
        if total_hp < min_hp:
            continue
        
        start_time = max(latest_arrival, t_lower)
        if start_time > t_upper or start_time + svc_dur > planning_horizon:
            continue
        
        tug_ids = [t['id'] for t in selected]
        transit_to = [transit_speed_level] * len(selected)
        transit_from = [transit_speed_level] * len(selected)
        
        if len(tug_ids) == 1:
            op = AppendTaskOperator(
                tugboat_ids=tug_ids[0],
                task_id=task_id,
                start_time=start_time,
                service_speed=service_speed_level,
                transit_speeds_to=transit_to[0],
                transit_speeds_from=transit_from[0]
            )
        else:
            op = AppendTaskOperator(
                tugboat_ids=tug_ids,
                task_id=task_id,
                start_time=start_time,
                service_speed=service_speed_level,
                transit_speeds_to=transit_to,
                transit_speeds_from=transit_from
            )
        return op, {}
    
    return None, {}
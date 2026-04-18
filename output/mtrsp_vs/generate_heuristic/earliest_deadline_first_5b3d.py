from src.problems.mtrsp_vs.components import *

def earliest_deadline_first_5b3d(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Earliest Deadline First (EDF) constructive heuristic for MTRSP-VS.
    
    This heuristic prioritizes tasks by their latest allowable start time (upper time window bound)
    in ascending order. For each unassigned task (starting from the most urgent), it finds
    available tugboat(s) that can reach the task within its time window, selects the nearest
    tugboat(s) that together meet the horsepower requirement, and uses medium speed for transit
    and service as a balanced default.
    
    Args:
        problem_state (dict): Required keys:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - task_min_horsepower (list[float]): Minimum horsepower required for each task
            - task_max_tugs (list[int]): Maximum tugboats allowed per task
            - task_time_window_lower (list[float]): Earliest start time for each task
            - task_time_window_upper (list[float]): Latest start time for each task
            - task_service_distance (list[float]): Service distance for each task
            - tugboat_horsepower (list[float]): Horsepower of each tugboat
            - tugboat_fuel_capacity (list[float]): Fuel capacity of each tugboat
            - tugboat_alpha (list[float]): Service fuel consumption coefficient
            - tugboat_beta (list[float]): Transit fuel consumption coefficient
            - speed_values (list[float]): Speed values for each level
            - speed_power_coefficients (list[float]): Power coefficients for each speed level
            - distance_matrix (dict[str, float]): Sparse distance matrix
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current solution instance
        algorithm_data (dict): Not used by this algorithm.
        **kwargs:
            - default_speed_level (int): Default speed level (0=slow, 1=medium, 2=fast). Default: 1.
    
    Returns:
        AppendTaskOperator or None: Operator to append the task, or None if no feasible assignment.
        dict: Empty dictionary.
    """
    default_speed_level = kwargs.get('default_speed_level', 1)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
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
    
    speed = speed_values[default_speed_level]
    power_coeff = speed_power_coefficients[default_speed_level]
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, {}
    
    unassigned_tasks.sort(key=lambda t: task_time_window_upper[t - 1])
    
    for task_id in unassigned_tasks:
        task_idx = task_id - 1
        min_hp_required = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        tw_lower = task_time_window_lower[task_idx]
        tw_upper = task_time_window_upper[task_idx]
        service_dist = task_service_distance[task_idx]
        service_time = service_dist / speed
        
        candidates = []
        for k in range(num_tugboats):
            route = current_solution.routes[k]
            if not route:
                current_node = -1
                available_time = 0.0
                fuel_used = 0.0
            else:
                last_task = route[-1]
                current_node = last_task
                start_t = current_solution.task_start_times[last_task]
                svc_spd_lvl = current_solution.task_service_speeds[last_task]
                svc_spd = speed_values[svc_spd_lvl]
                svc_t = task_service_distance[last_task - 1] / svc_spd
                available_time = start_t + svc_t
                
                fuel_used = 0.0
                for tsk in route:
                    tsk_idx = tsk - 1
                    s_lvl = current_solution.task_service_speeds[tsk]
                    s_pwr = speed_power_coefficients[s_lvl]
                    s_spd = speed_values[s_lvl]
                    s_time = task_service_distance[tsk_idx] / s_spd
                    fuel_used += tugboat_alpha[k] * s_pwr * tugboat_horsepower[k] * s_time
                
                prev = -1
                for tsk in route:
                    arc = (k, prev, tsk)
                    if arc in current_solution.transit_speeds:
                        t_lvl = current_solution.transit_speeds[arc]
                        t_pwr = speed_power_coefficients[t_lvl]
                        t_spd = speed_values[t_lvl]
                        dkey = f'0_{tsk}' if prev == -1 else f'{prev}_{tsk}'
                        if dkey in distance_matrix:
                            d = distance_matrix[dkey]
                            fuel_used += tugboat_beta[k] * t_pwr * tugboat_horsepower[k] * (d / t_spd)
                    prev = tsk
            
            dkey = f'0_{task_id}' if current_node == -1 else f'{current_node}_{task_id}'
            transit_dist = distance_matrix.get(dkey, float('inf'))
            if transit_dist == float('inf'):
                continue
            
            transit_time = transit_dist / speed
            arrival_time = available_time + transit_time
            if arrival_time > tw_upper:
                continue
            
            start_time = max(arrival_time, tw_lower)
            if start_time + service_time > planning_horizon:
                continue
            
            task_fuel = (tugboat_beta[k] * power_coeff * tugboat_horsepower[k] * transit_time +
                        tugboat_alpha[k] * power_coeff * tugboat_horsepower[k] * service_time)
            
            ret_key = f'{task_id}_{num_tasks + 1}'
            ret_dist = distance_matrix.get(ret_key, 0.0)
            ret_fuel = tugboat_beta[k] * power_coeff * tugboat_horsepower[k] * (ret_dist / speed)
            
            if fuel_used + task_fuel + ret_fuel > tugboat_fuel_capacity[k]:
                continue
            
            candidates.append({'id': k, 'node': current_node, 'start': start_time, 
                             'dist': transit_dist, 'hp': tugboat_horsepower[k]})
        
        if not candidates:
            continue
        
        candidates.sort(key=lambda c: c['dist'])
        
        selected = []
        total_hp = 0.0
        max_start = 0.0
        for c in candidates:
            if len(selected) >= max_tugs:
                break
            selected.append(c)
            total_hp += c['hp']
            max_start = max(max_start, c['start'])
            if total_hp >= min_hp_required:
                break
        
        if total_hp < min_hp_required:
            continue
        
        final_start = max(max_start, tw_lower)
        if final_start > tw_upper or final_start + service_time > planning_horizon:
            continue
        
        tugboat_ids = [c['id'] for c in selected]
        transit_speeds_to = [default_speed_level] * len(selected)
        transit_speeds_from = [default_speed_level] * len(selected)
        
        operator = AppendTaskOperator(
            tugboat_ids=tugboat_ids,
            task_id=task_id,
            start_time=final_start,
            service_speed=default_speed_level,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=transit_speeds_from
        )
        return operator, {}
    
    return None, {}
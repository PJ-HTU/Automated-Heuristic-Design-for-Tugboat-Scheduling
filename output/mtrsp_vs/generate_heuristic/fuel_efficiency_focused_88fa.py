from src.problems.mtrsp_vs.components import *

def fuel_efficiency_focused_88fa(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Fuel Efficiency Focused Heuristic for MTRSP-VS.
    
    This heuristic prioritizes tasks with minimal fuel consumption ratio (service distance / time window width).
    It selects tugboats with lower fuel consumption coefficients and defaults to slow speed, upgrading only when needed.
    
    Args:
        problem_state (dict): Required keys:
            - num_tasks (int): Total number of tasks
            - num_tugboats (int): Total number of tugboats
            - task_min_horsepower (list[float]): Min horsepower required per task
            - task_time_window_lower (list[float]): Earliest start time per task
            - task_time_window_upper (list[float]): Latest start time per task
            - task_service_distance (list[float]): Service distance per task
            - tugboat_horsepower (list[float]): Horsepower per tugboat
            - tugboat_fuel_capacity (list[float]): Fuel capacity per tugboat
            - tugboat_alpha (list[float]): Service fuel coefficient per tugboat
            - tugboat_beta (list[float]): Transit fuel coefficient per tugboat
            - speed_values (list[float]): Speed values for each level
            - speed_power_coefficients (list[float]): Power coefficients per speed level
            - distance_matrix (dict[str, float]): Distance matrix
            - planning_horizon (float): Maximum planning time
            - current_solution (Solution): Current solution instance
        algorithm_data (dict): Not used.
        **kwargs: fuel_efficiency_weight (float, default 1.0), time_flexibility_weight (float, default 1.0)
    
    Returns:
        tuple: (AppendTaskOperator or None, empty dict)
    """
    fuel_efficiency_weight = kwargs.get('fuel_efficiency_weight', 1.0)
    time_flexibility_weight = kwargs.get('time_flexibility_weight', 1.0)
    min_tw_width = kwargs.get('min_time_window_width', 0.1)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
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
    
    SLOW = 0
    MEDIUM = 1
    
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, {}
    
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_width = max(task_time_window_upper[idx] - task_time_window_lower[idx], min_tw_width)
        score = (fuel_efficiency_weight * task_service_distance[idx]) / (time_flexibility_weight * tw_width)
        task_scores.append((tid, score))
    task_scores.sort(key=lambda x: x[1])
    
    tug_eff = [(k, tugboat_alpha[k] + tugboat_beta[k]) for k in range(num_tugboats)]
    tug_eff.sort(key=lambda x: x[1])
    
    def get_tug_state(k):
        route = current_solution.routes[k]
        if len(route) == 0:
            return 0, 0.0
        last_task = route[-1]
        st = current_solution.task_start_times[last_task]
        ss = current_solution.task_service_speeds[last_task]
        stime = task_service_distance[last_task - 1] / speed_values[ss]
        return last_task, st + stime
    
    def get_fuel_used(k):
        route = current_solution.routes[k]
        if len(route) == 0:
            return 0.0
        fuel = 0.0
        hp = tugboat_horsepower[k]
        alpha = tugboat_alpha[k]
        beta = tugboat_beta[k]
        prev = -1
        for tid in route:
            tkey = (k, prev, tid)
            tspeed = current_solution.transit_speeds.get(tkey, MEDIUM)
            if prev == -1 or prev == 0:
                dkey = f'0_{tid}'
            else:
                dkey = f'{prev}_{tid}'
            tdist = distance_matrix.get(dkey, 0.0)
            if tdist > 0:
                fuel += beta * speed_power_coefficients[tspeed] * hp * (tdist / speed_values[tspeed])
            sspeed = current_solution.task_service_speeds.get(tid, MEDIUM)
            sdist = task_service_distance[tid - 1]
            fuel += alpha * speed_power_coefficients[sspeed] * hp * (sdist / speed_values[sspeed])
            prev = tid
        return fuel
    
    for tid, _ in task_scores:
        idx = tid - 1
        req_hp = task_min_horsepower[idx]
        tw_lo = task_time_window_lower[idx]
        tw_up = task_time_window_upper[idx]
        sdist = task_service_distance[idx]
        
        for k, _ in tug_eff:
            if tugboat_horsepower[k] < req_hp:
                continue
            
            cur_pos, avail_time = get_tug_state(k)
            if cur_pos == 0:
                dkey = f'0_{tid}'
            else:
                dkey = f'{cur_pos}_{tid}'
            tdist = distance_matrix.get(dkey, 0.0)
            
            best_tspeed = None
            for tspeed in [SLOW, MEDIUM]:
                ttime = tdist / speed_values[tspeed]
                arr = avail_time + ttime
                if arr <= tw_up:
                    best_tspeed = tspeed
                    break
            
            if best_tspeed is None:
                continue
            
            arr_time = avail_time + tdist / speed_values[best_tspeed]
            start_time = max(arr_time, tw_lo)
            if start_time > tw_up:
                continue
            
            best_sspeed = None
            for sspeed in [SLOW, MEDIUM]:
                stime = sdist / speed_values[sspeed]
                if start_time + stime <= planning_horizon:
                    best_sspeed = sspeed
                    break
            
            if best_sspeed is None:
                continue
            
            hp = tugboat_horsepower[k]
            alpha = tugboat_alpha[k]
            beta = tugboat_beta[k]
            tfuel = beta * speed_power_coefficients[best_tspeed] * hp * (tdist / speed_values[best_tspeed])
            sfuel = alpha * speed_power_coefficients[best_sspeed] * hp * (sdist / speed_values[best_sspeed])
            ret_key = f'{tid}_{num_tasks + 1}'
            ret_dist = distance_matrix.get(ret_key, 0.0)
            ret_fuel = beta * speed_power_coefficients[SLOW] * hp * (ret_dist / speed_values[SLOW])
            
            fuel_used = get_fuel_used(k)
            total_fuel = fuel_used + tfuel + sfuel + ret_fuel
            
            if total_fuel <= tugboat_fuel_capacity[k]:
                prev_node = -1 if cur_pos == 0 else cur_pos
                op = AppendTaskOperator(
                    tugboat_ids=k,
                    task_id=tid,
                    start_time=start_time,
                    service_speed=best_sspeed,
                    transit_speeds_to=best_tspeed,
                    transit_speeds_from=SLOW
                )
                return op, {}
    
    return None, {}
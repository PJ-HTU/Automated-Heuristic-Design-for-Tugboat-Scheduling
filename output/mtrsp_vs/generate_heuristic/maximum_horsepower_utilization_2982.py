from src.problems.mtrsp_vs.components import *

def maximum_horsepower_utilization_2982(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """Maximum Horsepower Utilization Heuristic for MTRSP-VS.
    
    Prioritizes tasks by horsepower requirement (highest first), assigns most powerful
    tugboats, uses medium speed by default but switches to slow when fuel is low.
    
    Args:
        problem_state (dict): Required keys: num_tasks, num_tugboats, task_min_horsepower,
            task_max_tugs, task_time_window_lower, task_time_window_upper, task_service_distance,
            tugboat_horsepower, tugboat_fuel_capacity, tugboat_alpha, tugboat_beta,
            speed_values, speed_power_coefficients, distance_matrix, planning_horizon, current_solution
        algorithm_data (dict): Not used.
        **kwargs: fuel_threshold (float, default 0.4), default_speed (int, default 1),
                  low_fuel_speed (int, default 0)
    
    Returns:
        tuple: (AppendTaskOperator or None, empty dict)
    """
    fuel_threshold = kwargs.get('fuel_threshold', 0.4)
    default_speed = kwargs.get('default_speed', 1)
    low_fuel_speed = kwargs.get('low_fuel_speed', 0)
    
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
    solution = problem_state['current_solution']
    
    def get_dist(f, t):
        if f == -1:
            return distance_matrix.get(f'0_{t}', 0.0)
        if t == num_tasks + 1:
            return distance_matrix.get(f'{f}_{num_tasks + 1}', 0.0)
        return distance_matrix.get(f'{f}_{t}', 0.0)
    
    def get_tug_state(k):
        route = solution.routes[k]
        if not route:
            return -1, 0.0, tugboat_fuel_capacity[k]
        last = route[-1]
        st = solution.task_start_times.get(last, 0.0)
        sp = solution.task_service_speeds.get(last, default_speed)
        stime = task_service_distance[last - 1] / speed_values[sp] if speed_values[sp] > 0 else 0
        fuel = tugboat_fuel_capacity[k]
        prev = -1
        for tid in route:
            tkey = (k, prev, tid)
            tsp = solution.transit_speeds.get(tkey, default_speed)
            d = get_dist(prev, tid)
            fuel -= tugboat_beta[k] * speed_power_coefficients[tsp] * tugboat_horsepower[k] * d / speed_values[tsp] if speed_values[tsp] > 0 else 0
            ssp = solution.task_service_speeds.get(tid, default_speed)
            fuel -= tugboat_alpha[k] * speed_power_coefficients[ssp] * tugboat_horsepower[k] * task_service_distance[tid - 1] / speed_values[ssp] if speed_values[ssp] > 0 else 0
            prev = tid
        return last, st + stime, fuel
    
    assigned = set(solution.task_tugboats.keys())
    unassigned = [t for t in range(1, num_tasks + 1) if t not in assigned]
    if not unassigned:
        return None, {}
    
    unassigned.sort(key=lambda t: task_min_horsepower[t - 1], reverse=True)
    
    for task_id in unassigned:
        tidx = task_id - 1
        min_hp = task_min_horsepower[tidx]
        max_t = task_max_tugs[tidx]
        tw_lo = task_time_window_lower[tidx]
        tw_hi = task_time_window_upper[tidx]
        sdist = task_service_distance[tidx]
        
        cands = []
        for k in range(num_tugboats):
            pos, avail, fuel_rem = get_tug_state(k)
            ratio = fuel_rem / tugboat_fuel_capacity[k] if tugboat_fuel_capacity[k] > 0 else 0
            tsp = low_fuel_speed if ratio < fuel_threshold else default_speed
            ssp = low_fuel_speed if ratio < fuel_threshold else default_speed
            
            d = get_dist(pos, task_id)
            tt = d / speed_values[tsp] if speed_values[tsp] > 0 else 1e9
            arr = avail + tt
            if arr > tw_hi:
                continue
            
            tf = tugboat_beta[k] * speed_power_coefficients[tsp] * tugboat_horsepower[k] * tt
            st = sdist / speed_values[ssp] if speed_values[ssp] > 0 else 0
            sf = tugboat_alpha[k] * speed_power_coefficients[ssp] * tugboat_horsepower[k] * st
            rd = get_dist(task_id, num_tasks + 1)
            rt = rd / speed_values[tsp] if speed_values[tsp] > 0 else 0
            rf = tugboat_beta[k] * speed_power_coefficients[tsp] * tugboat_horsepower[k] * rt
            
            if tf + sf + rf > fuel_rem:
                continue
            cands.append({'k': k, 'hp': tugboat_horsepower[k], 'arr': arr, 'tsp': tsp, 'ssp': ssp, 'pos': pos})
        
        if not cands:
            continue
        
        cands.sort(key=lambda c: c['hp'], reverse=True)
        sel = []
        hp_sum = 0.0
        max_arr = 0.0
        for c in cands:
            if len(sel) >= max_t or hp_sum >= min_hp:
                break
            sel.append(c)
            hp_sum += c['hp']
            max_arr = max(max_arr, c['arr'])
        
        if hp_sum < min_hp:
            continue
        
        start = max(tw_lo, max_arr)
        if start > tw_hi:
            continue
        
        ssp = sel[0]['ssp']
        st = sdist / speed_values[ssp] if speed_values[ssp] > 0 else 0
        if start + st > planning_horizon:
            continue
        
        tug_ids = [c['k'] for c in sel]
        tsps_to = [c['tsp'] for c in sel]
        tsps_from = [c['tsp'] for c in sel]
        
        if len(tug_ids) == 1:
            op = AppendTaskOperator(tug_ids[0], task_id, start, ssp, tsps_to[0], tsps_from[0])
        else:
            op = AppendTaskOperator(tug_ids, task_id, start, ssp, tsps_to, tsps_from)
        return op, {}
    
    return None, {}
from src.problems.mtrsp_vs.components import *
from typing import Optional

def nearest_neighbor_greedy_90de(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[AppendTaskOperator], dict]:
    """Nearest Neighbor Greedy heuristic for MTRSP-VS problem.
    
    Builds solution by iteratively selecting the task with minimum transit distance
    from any available tugboat's current position, considering feasibility constraints.
    
    Algorithm:
    1. Find all unassigned tasks
    2. For each task, evaluate all tugboats for minimum distance assignment
    3. Check feasibility: time window, fuel capacity, horsepower
    4. Select best (task, tugboat) pair and determine adaptive speeds
    5. Return AppendTaskOperator or None if no feasible assignment
    
    Returns None when no unassigned tasks remain or no feasible assignment exists.
    
    Args:
        problem_state (dict): Problem state with keys: num_tasks, num_tugboats,
            task_min_horsepower, task_time_window_lower/upper, task_service_distance,
            tugboat_horsepower, tugboat_fuel_capacity, tugboat_alpha, tugboat_beta,
            speed_values, speed_power_coefficients, distance_matrix, planning_horizon,
            current_solution
        algorithm_data (dict): Not used.
        **kwargs: time_slack_tight (float, default 1.0), time_slack_loose (float, default 3.0),
            fuel_threshold (float, default 0.4)
    
    Returns:
        AppendTaskOperator or None, empty dict
    """
    time_slack_tight = kwargs.get('time_slack_tight', 1.0)
    time_slack_loose = kwargs.get('time_slack_loose', 3.0)
    fuel_threshold = kwargs.get('fuel_threshold', 0.4)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    speeds = problem_state['speed_values']
    power_coef = problem_state['speed_power_coefficients']
    dist_matrix = problem_state['distance_matrix']
    horizon = problem_state['planning_horizon']
    sol = problem_state['current_solution']
    
    SLOW, MEDIUM, FAST = 0, 1, 2
    
    assigned = set(sol.task_tugboats.keys())
    unassigned = [t for t in range(1, num_tasks + 1) if t not in assigned]
    if not unassigned:
        return None, {}
    
    def get_dist(i, j):
        return dist_matrix.get(f"{i}_{j}", float('inf'))
    
    def transit_time(d, spd):
        return d / speeds[spd] if speeds[spd] > 0 else float('inf')
    
    def service_time(tid, spd):
        return service_dist[tid - 1] / speeds[spd] if speeds[spd] > 0 else float('inf')
    
    def transit_fuel(k, d, spd):
        return tug_beta[k] * power_coef[spd] * tug_hp[k] * transit_time(d, spd)
    
    def service_fuel(k, tid, spd):
        return tug_alpha[k] * power_coef[spd] * tug_hp[k] * service_time(tid, spd)
    
    tug_states = []
    for k in range(num_tugboats):
        route = sol.routes[k]
        if not route:
            tug_states.append({'pos': 0, 'time': 0.0, 'fuel_used': 0.0})
        else:
            last = route[-1]
            t = sol.task_start_times[last] + service_time(last, sol.task_service_speeds[last])
            fuel = 0.0
            prev = -1
            for i, task in enumerate(route):
                fr = 0 if i == 0 else route[i - 1]
                ts = sol.transit_speeds.get((k, prev, task), MEDIUM)
                d = get_dist(fr, task)
                if d < float('inf'):
                    fuel += transit_fuel(k, d, ts)
                fuel += service_fuel(k, task, sol.task_service_speeds.get(task, MEDIUM))
                prev = task
            tug_states.append({'pos': last, 'time': t, 'fuel_used': fuel})
    
    best = None
    best_dist = float('inf')
    
    for tid in unassigned:
        tidx = tid - 1
        req_hp = task_min_hp[tidx]
        a_s, b_s = tw_lower[tidx], tw_upper[tidx]
        
        for k in range(num_tugboats):
            if tug_hp[k] < req_hp:
                continue
            
            st = tug_states[k]
            d = get_dist(st['pos'], tid)
            if d == float('inf'):
                continue
            
            arr_fast = st['time'] + transit_time(d, FAST)
            if arr_fast > b_s:
                continue
            
            arr_med = st['time'] + transit_time(d, MEDIUM)
            arr_slow = st['time'] + transit_time(d, SLOW)
            
            if arr_slow <= b_s and (b_s - arr_slow) >= time_slack_loose:
                tr_spd, arr = SLOW, arr_slow
            elif arr_med <= b_s and (b_s - arr_med) >= time_slack_tight:
                tr_spd, arr = MEDIUM, arr_med
            else:
                tr_spd, arr = FAST, arr_fast
            
            start = max(arr, a_s)
            if start > b_s:
                continue
            
            fuel_rem = tug_fuel_cap[k] - st['fuel_used']
            fuel_ratio = fuel_rem / tug_fuel_cap[k] if tug_fuel_cap[k] > 0 else 0
            sv_spd = SLOW if fuel_ratio < fuel_threshold else MEDIUM
            
            tr_fuel = transit_fuel(k, d, tr_spd)
            sv_fuel = service_fuel(k, tid, sv_spd)
            ret_dist = get_dist(tid, num_tasks + 1)
            ret_fuel = transit_fuel(k, ret_dist, MEDIUM) if ret_dist < float('inf') else 0
            
            if tr_fuel + sv_fuel + ret_fuel > fuel_rem:
                continue
            
            end_time = start + service_time(tid, sv_spd)
            if end_time > horizon:
                continue
            
            if d < best_dist:
                best_dist = d
                best = {'tid': tid, 'k': k, 'start': start, 'sv_spd': sv_spd, 'tr_spd': tr_spd}
    
    if best is None:
        return None, {}
    
    k = best['k']
    prev_node = -1 if not sol.routes[k] else sol.routes[k][-1]
    
    op = AppendTaskOperator(
        tugboat_ids=best['k'],
        task_id=best['tid'],
        start_time=best['start'],
        service_speed=best['sv_spd'],
        transit_speeds_to=best['tr_spd'],
        transit_speeds_from=MEDIUM
    )
    return op, {}
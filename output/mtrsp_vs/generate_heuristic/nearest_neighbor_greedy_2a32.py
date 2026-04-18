from src.problems.mtrsp_vs.components import *

def nearest_neighbor_greedy_2a32(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """Nearest Neighbor Greedy heuristic for MTRSP-VS.
    
    This heuristic builds a solution by iteratively selecting the unassigned task 
    that has the minimum transit distance from any available tugboat's current location.
    
    Algorithm workflow:
    1. Get all unassigned tasks from the current solution
    2. For each unassigned task, compute the transit distance from each tugboat
    3. Select the task with minimum distance (breaking ties by earliest time window)
    4. Find tugboat(s) meeting horsepower requirements
    5. Determine transit speed: medium default, fast if late, slow if early
    6. Use medium service speed by default
    7. Return AppendTaskOperator to add this task
    
    Returns None if no unassigned tasks or no feasible assignment exists.
    
    Args:
        problem_state (dict): Required keys: num_tasks, num_tugboats, task_min_horsepower,
            task_max_tugs, task_time_window_lower, task_time_window_upper, task_service_distance,
            tugboat_horsepower, tugboat_fuel_capacity, speed_values, distance_matrix,
            planning_horizon, current_solution, get_unassigned_tasks, get_tugboat_state,
            compute_arrival_time, calculate_fuel_consumption
        algorithm_data (dict): Not used.
        **kwargs: early_slack_threshold (float, default 1.0), late_threshold (float, default 0.5),
            default_transit_speed (int, default 1), default_service_speed (int, default 1),
            fuel_safety_margin (float, default 0.05)
    
    Returns:
        AppendTaskOperator or None, empty dict
    """
    early_slack_threshold = kwargs.get('early_slack_threshold', 1.0)
    late_threshold = kwargs.get('late_threshold', 0.5)
    default_transit_speed = kwargs.get('default_transit_speed', 1)
    default_service_speed = kwargs.get('default_service_speed', 1)
    fuel_safety_margin = kwargs.get('fuel_safety_margin', 0.05)
    
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_distance = problem_state['task_service_distance']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    speed_values = problem_state['speed_values']
    distance_matrix = problem_state['distance_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_solution = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    calculate_fuel_consumption = problem_state['calculate_fuel_consumption']
    
    SLOW, MEDIUM, FAST = 0, 1, 2
    
    unassigned_tasks = get_unassigned_tasks(current_solution)
    if not unassigned_tasks:
        return None, {}
    
    tugboat_states = {k: get_tugboat_state(k, current_solution) for k in range(num_tugboats)}
    
    task_tug_dist = []
    for task_id in unassigned_tasks:
        task_idx = task_id - 1
        for k in range(num_tugboats):
            loc = tugboat_states[k]['current_location']
            dist_key = f'0_{task_id}' if loc == -1 else f'{loc}_{task_id}'
            if dist_key in distance_matrix:
                task_tug_dist.append((distance_matrix[dist_key], task_id, k, task_time_window_lower[task_idx]))
    
    if not task_tug_dist:
        return None, {}
    
    task_tug_dist.sort(key=lambda x: (x[0], x[3]))
    
    task_min_dist = {}
    for dist, tid, tug, tw in task_tug_dist:
        if tid not in task_min_dist:
            task_min_dist[tid] = (dist, tw)
    
    sorted_tasks = sorted(task_min_dist.keys(), key=lambda t: (task_min_dist[t][0], task_min_dist[t][1]))
    
    for task_id in sorted_tasks:
        task_idx = task_id - 1
        min_hp = task_min_horsepower[task_idx]
        max_tugs = task_max_tugs[task_idx]
        tw_lo = task_time_window_lower[task_idx]
        tw_hi = task_time_window_upper[task_idx]
        svc_dist = task_service_distance[task_idx]
        
        candidates = [(d, t) for d, tid, t, _ in task_tug_dist if tid == task_id]
        candidates.sort()
        
        for _, tug_id in candidates:
            if tugboat_horsepower[tug_id] < min_hp:
                continue
            state = tugboat_states[tug_id]
            loc = state['current_location']
            fuel_used = state['fuel_used']
            
            arr_med = compute_arrival_time(tug_id, task_id, MEDIUM, current_solution)
            if arr_med > tw_lo + late_threshold:
                tr_spd, arr = FAST, compute_arrival_time(tug_id, task_id, FAST, current_solution)
            elif arr_med < tw_lo - early_slack_threshold:
                tr_spd, arr = SLOW, compute_arrival_time(tug_id, task_id, SLOW, current_solution)
                if arr > tw_lo + late_threshold:
                    tr_spd, arr = MEDIUM, arr_med
            else:
                tr_spd, arr = default_transit_speed, arr_med
            
            start = max(arr, tw_lo)
            if start > tw_hi:
                continue
            
            svc_spd = default_service_speed
            svc_time = svc_dist / speed_values[svc_spd]
            if start + svc_time > planning_horizon:
                svc_spd = FAST
                svc_time = svc_dist / speed_values[svc_spd]
                if start + svc_time > planning_horizon:
                    continue
            
            fuel_info = calculate_fuel_consumption(tug_id, loc, task_id, tr_spd, svc_spd, True)
            if fuel_used + fuel_info['total_fuel'] > tugboat_fuel_capacity[tug_id] * (1 - fuel_safety_margin):
                continue
            
            return AppendTaskOperator(tug_id, task_id, start, svc_spd, tr_spd, MEDIUM), {}
        
        if max_tugs > 1:
            sel_tugs, sel_tr_spd, sel_ret_spd, tot_hp, max_arr = [], [], [], 0, 0
            for _, tug_id in candidates:
                if len(sel_tugs) >= max_tugs:
                    break
                state = tugboat_states[tug_id]
                loc, fuel_used = state['current_location'], state['fuel_used']
                arr_med = compute_arrival_time(tug_id, task_id, MEDIUM, current_solution)
                if arr_med > tw_lo + late_threshold:
                    tr_spd, arr = FAST, compute_arrival_time(tug_id, task_id, FAST, current_solution)
                elif arr_med < tw_lo - early_slack_threshold:
                    tr_spd, arr = SLOW, compute_arrival_time(tug_id, task_id, SLOW, current_solution)
                    if arr > tw_lo + late_threshold:
                        tr_spd, arr = MEDIUM, arr_med
                else:
                    tr_spd, arr = default_transit_speed, arr_med
                tentative_start = max(arr, tw_lo, max_arr)
                if tentative_start > tw_hi:
                    continue
                svc_spd = default_service_speed
                svc_time = svc_dist / speed_values[svc_spd]
                if tentative_start + svc_time > planning_horizon:
                    svc_spd = FAST
                    svc_time = svc_dist / speed_values[svc_spd]
                    if tentative_start + svc_time > planning_horizon:
                        continue
                fuel_info = calculate_fuel_consumption(tug_id, loc, task_id, tr_spd, svc_spd, True)
                if fuel_used + fuel_info['total_fuel'] > tugboat_fuel_capacity[tug_id] * (1 - fuel_safety_margin):
                    continue
                sel_tugs.append(tug_id)
                sel_tr_spd.append(tr_spd)
                sel_ret_spd.append(MEDIUM)
                tot_hp += tugboat_horsepower[tug_id]
                max_arr = max(max_arr, arr)
                if tot_hp >= min_hp:
                    start = max(max_arr, tw_lo)
                    return AppendTaskOperator(sel_tugs, task_id, start, svc_spd, sel_tr_spd, sel_ret_spd), {}
    
    return None, {}
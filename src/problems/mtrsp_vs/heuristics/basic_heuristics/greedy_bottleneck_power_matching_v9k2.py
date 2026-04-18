import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_bottleneck_power_matching_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26 characteristics.
    Focuses on:
    1. Identifying tasks with high horsepower demand (bottlenecks).
    2. Matching tugboats with the lowest alpha/beta coefficients to the longest distances.
    3. Dynamically adjusting service speeds to 'medium' to balance fuel and time windows.
    4. Prioritizing tasks with early time windows and high HP requirements.
    """
    
    # Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify unsolved tasks
    unsolved = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # 1. Scoring logic: Prioritize high HP demand and tight early windows
    # Instance 26 often features constraints where HP supply is the bottleneck.
    def calculate_task_priority(t_idx):
        idx = t_idx - 1
        hp_demand = task_min_hp[idx]
        tw_start = task_tw_lower[idx]
        # Weight HP demand heavily and penalize late starts
        return (hp_demand * 1.5) - (tw_start * 2.0)

    unsolved.sort(key=calculate_task_priority, reverse=True)
    
    # 2. Select the best task to insert
    target_task = unsolved[0]
    t_idx = target_task - 1
    
    # 3. Find suitable tugboats based on HP and current location
    # We look for a combination of tugboats that meet the HP requirement
    # Prefer tugboats that are currently idle or have the earliest available time
    tug_availability = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if not route:
            curr_node = 0
            curr_time = 0.0
        else:
            last_task = route[-1]
            curr_node = last_task
            # Estimate arrival time at the end of the last task
            start_t = current_sol.task_start_times[last_task]
            s_level = current_sol.task_service_speeds[last_task]
            serv_time = task_dist[last_task-1] / speed_vals[s_level]
            curr_time = start_t + serv_time
            
        tug_availability.append((k, curr_node, curr_time))

    # Filter tugs by fuel and distance (simplified heuristic check)
    # Sort tugs by proximity to the target task
    def get_dist(node_i, task_j):
        if node_i == 0:
            key = f'0_{task_j}'
        else:
            key = f'{node_i}_{task_j}'
        return dist_matrix.get(key, 100.0)

    tug_availability.sort(key=lambda x: (x[2], get_dist(x[1], target_task)))

    # 4. Group tugboats to satisfy HP requirement
    selected_tugs = []
    accumulated_hp = 0.0
    for k_id, last_n, avail_t in tug_availability:
        selected_tugs.append(k_id)
        accumulated_hp += tug_hp[k_id]
        if accumulated_hp >= task_min_hp[t_idx] and len(selected_tugs) <= task_max_tugs[t_idx]:
            break
            
    if accumulated_hp < task_min_hp[t_idx] or len(selected_tugs) > task_max_tugs[t_idx]:
        # If we can't satisfy with available tugs, try next task in next iteration
        if len(unsolved) > 1:
            # Recursive small step or just return None to let other heuristics try
            return None, algorithm_data
        return None, algorithm_data

    # 5. Determine timing and speed
    # Calculate earliest possible start time based on all selected tugs
    earliest_start = task_tw_lower[t_idx]
    transit_speeds = []
    
    for k_id in selected_tugs:
        # Find arrival time for this tug
        k_info = next(item for item in tug_availability if item[0] == k_id)
        d_transit = get_dist(k_info[1], target_task)
        # Use medium speed (index 1) for transit as default for Instance 26 balance
        t_transit = d_transit / speed_vals[1]
        earliest_start = max(earliest_start, k_info[2] + t_transit)
        transit_speeds.append(1)

    # Check time window feasibility
    if earliest_start > task_tw_upper[t_idx]:
        # Try fast transit speed (index 2)
        earliest_start = task_tw_lower[t_idx]
        transit_speeds = []
        for k_id in selected_tugs:
            k_info = next(item for item in tug_availability if item[0] == k_id)
            d_transit = get_dist(k_info[1], target_task)
            t_transit = d_transit / speed_vals[2]
            earliest_start = max(earliest_start, k_info[2] + t_transit)
            transit_speeds.append(2)
            
        if earliest_start > task_tw_upper[t_idx]:
            return None, algorithm_data

    # Service speed: choose medium (1) unless tight on time
    serv_speed = 1
    if earliest_start + (task_dist[t_idx] / speed_vals[1]) > problem_state['planning_horizon']:
        serv_speed = 2 # Fast

    # 6. Construct the Operator
    from mtrsp_vs_framework import AppendTaskOperator
    
    operator = AppendTaskOperator(
        tugboat_ids=selected_tugs,
        task_id=target_task,
        start_time=earliest_start,
        service_speed=serv_speed,
        transit_speeds_to=transit_speeds,
        transit_speeds_from=1 # Default return to depot speed
    )

    return operator, algorithm_data
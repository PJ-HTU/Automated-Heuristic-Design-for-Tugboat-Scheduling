import math
from typing import List, Dict, Union, Tuple, Optional

def robust_bottleneck_collaborative_f4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic focusing on Bottleneck Task Resolution with strict feasibility checks.
    Ensures synchronized start times for multi-tug tasks and validates fuel/time capacity.
    """
    
    # 1. Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_dist = problem_state['task_service_distance']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    solved_tasks = set(solution.task_tugboats.keys())
    
    # 2. Identify remaining tasks and rank by Bottleneck Score
    unsolved = []
    for s in range(1, num_tasks + 1):
        if s not in solved_tasks:
            # Score favors high HP and tight time windows
            width = max(0.1, tw_upper[s-1] - tw_lower[s-1])
            score = task_min_hp[s-1] / width
            unsolved.append((s, score))
    
    if not unsolved:
        return None, algorithm_data
    
    unsolved.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Pre-calculate tugboat current states (End time, Position, Fuel used)
    # We need to track fuel to ensure (C13) is not violated.
    tug_states = []
    for k in range(num_tugs):
        route = solution.routes[k]
        curr_fuel = 0.0
        curr_time = 0.0
        last_node = 0 # Depot
        
        # Reconstruct current fuel and time for tug k
        temp_last = -1 # internal logic for distance matrix
        for i, node in enumerate(route):
            from_key = '0' if i == 0 else str(route[i-1])
            dist_to = dist_matrix.get(f"{from_key}_{node}", 0.0)
            t_speed = solution.transit_speeds.get((k, -1 if i==0 else route[i-1], node), 1)
            
            # Transit
            curr_time += dist_to / speed_values[t_speed]
            curr_fuel += tug_beta[k] * tug_hp[k] * dist_to * (speed_values[t_speed]**2 / 1000.0)
            
            # Service
            s_speed = solution.task_service_speeds[node]
            s_dist = service_dist[node-1]
            # Task start time might be later than arrival due to time window
            curr_time = max(curr_time, solution.task_start_times[node])
            curr_time += s_dist / speed_values[s_speed]
            curr_fuel += tug_alpha[k] * tug_hp[k] * s_dist * (speed_values[s_speed]**2 / 1000.0)
            last_node = node
            
        tug_states.append({'id': k, 'time': curr_time, 'last_node': last_node, 'fuel': curr_fuel})

    # 4. Try tasks in order of bottleneck score
    for target_task, _ in unsolved:
        target_idx = target_task - 1
        
        # Filter tugboats that can reach this task within time window
        candidates = []
        for state in tug_states:
            k = state['id']
            dist_key = f"{state['last_node']}_{target_task}"
            dist = dist_matrix.get(dist_key, 999.0)
            
            # Check if reachable at fastest speed
            min_travel = dist / speed_values[2]
            if state['time'] + min_travel <= tw_upper[target_idx]:
                candidates.append((k, state, dist))
        
        # Sort candidates by earliest arrival at target
        candidates.sort(key=lambda x: x[1]['time'] + (x[2] / speed_values[2]))
        
        # 5. Greedy selection of tugboats to meet HP requirement
        selected_tugs = []
        accumulated_hp = 0.0
        for k, state, dist in candidates:
            selected_tugs.append((k, state, dist))
            accumulated_hp += tug_hp[k]
            if accumulated_hp >= task_min_hp[target_idx]:
                break
        
        if accumulated_hp < task_min_hp[target_idx] or len(selected_tugs) > task_max_tugs[target_idx]:
            continue # Try next task

        # 6. Synchronize Start Time and Speeds
        # Earliest start time is the max of (tw_lower) and (arrival times of all selected tugs)
        # We try to find a start_time and service_speed that works for everyone
        feasible_found = False
        for s_lvl in range(3): # Try service speeds (slow to fast)
            s_time = service_dist[target_idx] / speed_values[s_lvl]
            
            # Determine the earliest possible start time for this group
            earliest_possible_start = tw_lower[target_idx]
            tug_transit_speeds = []
            
            possible_for_all = True
            for k, state, dist in selected_tugs:
                # Find slowest transit speed that hits the window
                k_feasible_transit = False
                for t_lvl in range(3):
                    arr_time = state['time'] + (dist / speed_values[t_lvl])
                    if arr_time <= tw_upper[target_idx]:
                        earliest_possible_start = max(earliest_possible_start, arr_time)
                        tug_transit_speeds.append(t_lvl)
                        k_feasible_transit = True
                        break
                if not k_feasible_transit:
                    possible_for_all = False
                    break
            
            if not possible_for_all: continue

            # Validate start_time against tw_upper again (group synchronization)
            if earliest_possible_start > tw_upper[target_idx]: continue

            # Validate Fuel and Planning Horizon for all tugs
            final_transit_to = []
            for i, (k, state, dist) in enumerate(selected_tugs):
                # Recalculate transit speed based on synchronized start_time
                # (Try to slow down transit to save fuel if start_time is delayed by others)
                best_t_lvl = 0
                for t_lvl in range(3):
                    if state['time'] + (dist / speed_values[t_lvl]) <= earliest_possible_start + 1e-7:
                        best_t_lvl = t_lvl
                        break
                final_transit_to.append(best_t_lvl)
                
                # Check Fuel (C13)
                f_transit = tug_beta[k] * tug_hp[k] * dist * (speed_values[best_t_lvl]**2 / 1000.0)
                f_service = tug_alpha[k] * tug_hp[k] * service_dist[target_idx] * (speed_values[s_lvl]**2 / 1000.0)
                
                # Return to depot (C4/C13) - assume medium speed return
                dist_back = dist_matrix.get(f"{target_task}_{num_tasks + 1}", 0.0)
                f_back = tug_beta[k] * tug_hp[k] * dist_back * (speed_values[1]**2 / 1000.0)
                
                if state['fuel'] + f_transit + f_service + f_back > tug_fuel_cap[k]:
                    possible_for_all = False; break
                
                # Check Horizon (C10)
                if earliest_possible_start + s_time + (dist_back / speed_values[1]) > horizon + 1e-7:
                    possible_for_all = False; break
            
            if possible_for_all:
                # Success!
                return AppendTaskOperator(
                    tugboat_ids=[t[0] for t in selected_tugs],
                    task_id=target_task,
                    start_time=float(earliest_possible_start),
                    service_speed=s_lvl,
                    transit_speeds_to=final_transit_to,
                    transit_speeds_from=[1] * len(selected_tugs)
                ), algorithm_data

    return None, algorithm_data
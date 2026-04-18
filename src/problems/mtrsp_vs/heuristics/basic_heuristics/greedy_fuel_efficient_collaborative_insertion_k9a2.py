import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_fuel_efficient_collaborative_insertion_k9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #14 characterized by low algorithmic differentiation.
    Focuses on 'Horsepower-Tight' scheduling: finding the most fuel-efficient 
    combination of tugboats and speed levels to satisfy high-demand tasks 
    while maintaining temporal feasibility.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unexecuted tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # Sort unsolved tasks by a combination of time window 'earliness' and HP demand
    # Instance #14 benefits from addressing tight HP requirements early in the window
    unsolved_tasks.sort(key=lambda t: (
        problem_state['task_time_window_lower'][t-1],
        -problem_state['task_min_horsepower'][t-1]
    ))

    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    for task_id in unsolved_tasks:
        min_hp_req = problem_state['task_min_horsepower'][task_id-1]
        max_tugs_allowed = problem_state['task_max_tugs'][task_id-1]
        a_s = problem_state['task_time_window_lower'][task_id-1]
        b_s = problem_state['task_time_window_upper'][task_id-1]
        d_s = problem_state['task_service_distance'][task_id-1]
        
        # Candidate tugboats: sort by HP efficiency (lower alpha is better)
        tug_indices = list(range(num_tugs))
        tug_indices.sort(key=lambda k: problem_state['tugboat_alpha'][k])
        
        # Try different service speeds (prefer slower/medium for fuel efficiency)
        for s_speed_idx in [1, 0, 2]:
            service_time = d_s / speed_values[s_speed_idx]
            
            # Find a set of tugboats that can reach this task in time
            valid_tugs_for_task = []
            for k in tug_indices:
                route = current_sol.routes[k]
                last_node = route[-1] if route else -1 # -1 maps to depot in our logic
                
                # Determine "from" node key for distance matrix
                if last_node == -1:
                    dist_key = f"0_{task_id}"
                    arrival_at_prev = 0.0
                else:
                    dist_key = f"{last_node}_{task_id}"
                    # Calculate completion time of previous task
                    prev_start = current_sol.task_start_times[last_node]
                    prev_speed = current_sol.task_service_speeds[last_node]
                    prev_dist = problem_state['task_service_distance'][last_node-1]
                    arrival_at_prev = prev_start + (prev_dist / speed_values[prev_speed])

                if dist_key not in dist_matrix:
                    continue
                
                # Try fastest transit to see if it's even possible
                min_transit_time = dist_matrix[dist_key] / speed_values[2]
                if arrival_at_prev + min_transit_time <= b_s:
                    valid_tugs_for_task.append(k)
            
            # Try to find a subset of valid tugs that meet HP requirement
            # Greedily pick tugs that arrive earliest at the task
            valid_tugs_for_task.sort(key=lambda k: (
                0 if not current_sol.routes[k] else current_sol.task_start_times[current_sol.routes[k][-1]]
            ))
            
            selected_tugs = []
            current_hp = 0.0
            earliest_possible_start = a_s
            
            for k in valid_tugs_for_task:
                route = current_sol.routes[k]
                last_node = route[-1] if route else -1
                dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
                
                # Calculate earliest arrival for this tug at medium transit speed
                if last_node == -1:
                    prev_end = 0.0
                else:
                    prev_end = current_sol.task_start_times[last_node] + (problem_state['task_service_distance'][last_node-1] / speed_values[current_sol.task_service_speeds[last_node]])
                
                # Use medium speed (1) as default transit
                transit_time = dist_matrix[dist_key] / speed_values[1]
                arrival = prev_end + transit_time
                
                earliest_possible_start = max(earliest_possible_start, arrival)
                selected_tugs.append(k)
                current_hp += problem_state['tugboat_horsepower'][k]
                
                if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
                    # Check if start time is within window
                    if earliest_possible_start <= b_s:
                        # Found a valid combination!
                        # Determine transit speeds to the task
                        transit_speeds_to = []
                        for sel_k in selected_tugs:
                            route_k = current_sol.routes[sel_k]
                            prev_k = route_k[-1] if route_k else -1
                            dist_k = dist_matrix[f"0_{task_id}" if prev_k == -1 else f"{prev_k}_{task_id}"]
                            
                            # Select slowest transit speed that still meets the start_time
                            best_t_speed = 2
                            for ts in [0, 1, 2]:
                                if (0.0 if prev_k == -1 else (current_sol.task_start_times[prev_k] + problem_state['task_service_distance'][prev_k-1]/speed_values[current_sol.task_service_speeds[prev_k]])) + (dist_k/speed_values[ts]) <= earliest_possible_start + 1e-6:
                                    best_t_speed = ts
                                    break
                            transit_speeds_to.append(best_t_speed)
                        
                        # Return AppendTaskOperator
                        from .operators import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=earliest_possible_start,
                            service_speed=s_speed_idx,
                            transit_speeds_to=transit_speeds_to,
                            transit_speeds_from=1 # Default medium for return to depot
                        ), algorithm_data
                    else:
                        break # Start time exceeded
                
                if len(selected_tugs) >= max_tugs_allowed:
                    break

    return None, algorithm_data
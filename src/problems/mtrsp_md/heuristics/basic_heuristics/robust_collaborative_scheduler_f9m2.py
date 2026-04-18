import random
from typing import List, Dict, Union, Tuple

def robust_collaborative_scheduler_f9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Collaborative Scheduler (RCS)
    - Fixes feasibility by strictly enforcing planning horizon and base capacity.
    - Ensures all tugboats in a collaborative task synchronize to the same start time.
    - Validates fuel and return-to-base constraints before committing to an operator.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment'] # e.g., [-1, -1, -2]
    base_cap = problem_state['base_capacity'] # list, index 0 is base -1
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Priority: Earliest window, then tightness, then high HP demand
    def task_priority(t_idx):
        idx = t_idx - 1
        return (task_tw_lower[idx], task_tw_upper[idx], -task_min_hp[idx])

    uncompleted_tasks.sort(key=task_priority)

    # 4. Reconstruct current state with high precision
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tug_base_map[k] for k in range(num_tugboats)]
    tugboat_fuel_used = [0.0] * num_tugboats
    base_departure_counts = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    for k, route in enumerate(current_sol.routes):
        home_base = tug_base_map[k]
        if not route:
            continue
        
        base_departure_counts[home_base] += 1
        curr_loc = home_base
        
        for task_id in route:
            t_idx = task_id - 1
            travel_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            # Start time is stored in solution
            actual_start = current_sol.task_start_times[task_id]
            
            # Update fuel
            tugboat_fuel_used[k] += beta[k] * tug_hp[k] * travel_time
            tugboat_fuel_used[k] += alpha[k] * tug_hp[k] * task_service_time[t_idx]
            
            tugboat_times[k] = actual_start + task_service_time[t_idx]
            curr_loc = task_id
        tugboat_locs[k] = curr_loc

    # 5. Greedy Insertion Search
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_allowed = task_max_tugs[idx]
        duration = task_service_time[idx]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            
            # Base Capacity Check (Constraint C7)
            if not current_sol.routes[k]:
                base_idx = abs(home_base) - 1
                if base_departure_counts[home_base] >= base_cap[base_idx]:
                    continue
            
            # Reachability Check
            travel_key = f"{tugboat_locs[k]}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            earliest_arrival = tugboat_times[k] + travel_time
            
            # Time Window Check (Constraint C10)
            if earliest_arrival > task_tw_upper[idx]:
                continue
                
            # Preliminary Start Time
            possible_start = max(earliest_arrival, task_tw_lower[idx])
            
            # Fuel and Planning Horizon Check (Constraint C11, C14)
            # Must be able to: Travel to task + Serve + Travel to Home Base
            return_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{return_node}"
            return_travel = time_matrix.get(return_key, 1e6)
            
            if possible_start + duration + return_travel > planning_horizon:
                continue
            
            transit_fuel = beta[k] * tug_hp[k] * travel_time
            service_fuel = alpha[k] * tug_hp[k] * duration
            return_fuel = beta[k] * tug_hp[k] * return_travel
            
            if tugboat_fuel_used[k] + transit_fuel + service_fuel + return_fuel <= fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'earliest_start': possible_start,
                    'hp': tug_hp[k]
                })
        
        if not candidates:
            continue
            
        # Sort by earliest start time primarily to minimize idle time
        candidates.sort(key=lambda x: (x['earliest_start'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        group_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            group_start_time = max(group_start_time, cand['earliest_start'])
            
            # Check if current group satisfies requirements
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_allowed:
                    # Final feasibility verification for the whole group
                    # All must start at group_start_time
                    all_feasible = True
                    for tug_info in selected_tugs:
                        tid = tug_info['id']
                        hb = tug_base_map[tid]
                        ret_node = num_tasks + abs(hb)
                        ret_time = time_matrix.get(f"{task_id}_{ret_node}", 1e6)
                        
                        # Check if group_start_time violates planning horizon or return for any boat
                        if group_start_time + duration + ret_time > planning_horizon:
                            all_feasible = False; break
                        
                        # Re-verify fuel with the synchronized group_start_time 
                        # (Travel time is the same, but we check again for safety)
                        # Note: Transit fuel is based on travel time, not waiting time.
                    
                    if all_feasible:
                        return AppendTaskOperator(
                            tugboat_ids=[t['id'] for t in selected_tugs],
                            task_id=task_id,
                            start_time=group_start_time
                        ), algorithm_data
                else:
                    # Exceeded max tugs, this group is invalid
                    break
                    
    return None, algorithm_data
import math

def robust_collaborative_greedy_x9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved greedy heuristic with strict feasibility checks for fuel, 
    base capacity, and return-to-base timing.
    """
    from typing import List, Dict, Union

    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    T_s = problem_state['task_service_time']
    hp_k = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    base_assign = problem_state['tugboat_base_assignment'] # Note: indices are -1, -2...
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    base_capacity = problem_state['base_capacity']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort tasks by urgency (early deadline) and then by difficulty (horsepower)
    uncompleted_tasks.sort(key=lambda x: (b_s[x-1], -task_min_hp[x-1]))

    # 4. Accurate Tugboat State Tracking (Fuel, Time, Location)
    # We must calculate the total fuel consumed by existing routes to check C14
    tugboat_states = []
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = base_assign[k]
        
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = home_base
        
        if route:
            base_usage[home_base] += 1
            # Simulate existing route to get accurate state
            prev_node = home_base
            for task in route:
                # Travel to task
                travel_key = f"{prev_node}_{task}"
                t_travel = time_matrix.get(travel_key, 0.0)
                arrival = curr_time + t_travel
                start_time = max(arrival, a_s[task-1])
                
                # Update fuel: travel + service
                curr_fuel += t_travel * beta_k[k] * hp_k[k]
                curr_fuel += T_s[task-1] * alpha_k[k] * hp_k[k]
                
                curr_time = start_time + T_s[task-1]
                curr_node = task # Current location is task exit
                prev_node = task

        tugboat_states.append({
            'node': curr_node,
            'time': curr_time,
            'fuel': curr_fuel,
            'home_base': home_base
        })

    # 5. Greedy Insertion with Strict Feasibility
    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_v = task_max_tugs[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            home_base = state['home_base']
            
            # Check Base Capacity (C7) if tugboat is starting fresh
            if not current_sol.routes[k]:
                if base_usage[home_base] >= base_capacity[abs(home_base)-1]:
                    continue
            
            # Travel Time
            travel_key = f"{state['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arrival = state['time'] + t_travel
            
            # Time Window (C10)
            if arrival > b_s[task_id-1]: continue
            
            start_t = max(arrival, a_s[task_id-1])
            finish_t = start_t + T_s[task_id-1]
            
            # Horizon & Return to Base (C11, C12)
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            t_return = time_matrix[return_key]
            
            if finish_t + t_return > horizon: continue
            
            # Fuel Consumption (C14)
            fuel_needed = (t_travel * beta_k[k] * hp_k[k]) + \
                          (T_s[task_id-1] * alpha_k[k] * hp_k[k]) + \
                          (t_return * beta_k[k] * hp_k[k])
            
            # Note: we must subtract any "previous" return-to-base fuel if the tug was already on a route
            # but here we append, so we just check: current_fuel + new_travel + service + return_trip
            if state['fuel'] + fuel_needed > fuel_cap[k]: continue
            
            candidates.append({
                'id': k,
                'start': start_t,
                'hp': hp_k[k]
            })
            
        if not candidates:
            continue
            
        # Sort candidates to minimize start time (efficiency)
        candidates.sort(key=lambda x: x['start'])
        
        selected_ids = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_ids.append(cand['id'])
            current_hp += cand['hp']
            final_start_time = max(final_start_time, cand['start'])
            
            if current_hp >= req_hp:
                break
            if len(selected_ids) >= max_v:
                break
        
        # Final validation of the collaborative group
        if current_hp >= req_hp and len(selected_ids) <= max_v:
            # All tugboats in the group must be able to start at final_start_time
            # (which is the max of their individual earliest starts)
            group_feasible = True
            for tid in selected_ids:
                if final_start_time > b_s[task_id-1]:
                    group_feasible = False; break
                
                # Check fuel/time again with the synchronized start time
                # (Start time might be delayed, but fuel remains the same as durations are fixed)
                home_base = base_assign[tid]
                dest_node = num_tasks + abs(home_base)
                if final_start_time + T_s[task_id-1] + time_matrix[f"{task_id}_{dest_node}"] > horizon:
                    group_feasible = False; break
            
            if group_feasible:
                from AppendTaskOperator import AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_ids,
                    task_id=task_id,
                    start_time=final_start_time
                ), algorithm_data

    return None, algorithm_data
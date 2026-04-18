import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_greedy_v8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Greedy Heuristic with strict feasibility checking for Multi-Base TRSP.
    Fixes: Collaborative HP requirements, Fuel limits, Base Capacity, and Return-to-Base timing.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_service_time = problem_state['task_service_time']
    task_tw_low = problem_state['task_time_window_lower']
    task_tw_high = problem_state['task_time_window_upper']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity'] # indexed 0 to p-1 for bases -1 to -p

    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Calculate current base usage (number of tugboats dispatched)
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_usage[tug_bases[k]] += 1

    # Sort tasks by urgency (earliest start time)
    uncompleted_tasks.sort(key=lambda x: task_tw_low[x-1])

    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        
        # Find potential tugboats for this task
        potential_candidates = []
        for k in range(num_tugboats):
            home_base = tug_bases[k]
            route = current_sol.routes[k]
            
            # Check Base Capacity if tugboat is currently unused
            if len(route) == 0:
                base_idx = abs(home_base) - 1
                if base_usage[home_base] >= base_capacity[base_idx]:
                    continue
            
            # Determine last location and time
            if len(route) == 0:
                last_node = str(home_base)
                current_time = 0.0
                accumulated_fuel = 0.0
            else:
                last_task = route[-1]
                last_node = str(last_task)
                current_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
                # Note: Fuel calculation is simplified here but checked strictly below
                accumulated_fuel = 0.0 # Will re-calculate full route fuel

            # 1. Check Time Feasibility (Arrival)
            travel_key = f"{last_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 999.0)
            arrival_time = current_time + travel_time
            start_time = max(arrival_time, task_tw_low[task_id-1])
            
            if start_time > task_tw_high[task_id-1]:
                continue
                
            # 2. Check Return-to-Base Feasibility
            finish_time = start_time + task_service_time[task_id-1]
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            return_time = time_matrix.get(return_key, 999.0)
            
            if finish_time + return_time > planning_horizon:
                continue

            # 3. Check Fuel Feasibility
            # Calculate total fuel for the proposed new route: [Existing Tasks] + New Task + Return
            temp_route = route + [task_id]
            total_fuel = 0.0
            curr_loc = str(home_base)
            curr_t = 0.0
            
            fuel_possible = True
            for node in temp_route:
                # Travel to node
                t_travel = time_matrix.get(f"{curr_loc}_{node}", 999.0)
                total_fuel += t_travel * tug_beta[k] * tug_hp[k]
                # Service at node
                total_fuel += task_service_time[node-1] * tug_alpha[k] * tug_hp[k]
                # Update loc/time
                curr_loc = str(node)
                
            # Final leg to base
            total_fuel += time_matrix.get(f"{curr_loc}_{dest_node}", 999.0) * tug_beta[k] * tug_hp[k]
            
            if total_fuel > tug_fuel_cap[k]:
                continue
                
            potential_candidates.append({
                'id': k,
                'start_time': start_time,
                'hp': tug_hp[k]
            })

        # Try to form a collaborative group that meets HP requirements
        # Sort candidates by HP descending to minimize number of tugboats
        potential_candidates.sort(key=lambda x: x['hp'], reverse=True)
        
        selected_tugs = []
        current_hp_sum = 0.0
        latest_start = 0.0
        
        for cand in potential_candidates:
            selected_tugs.append(cand['id'])
            current_hp_sum += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp_sum >= req_hp:
                # Found a valid group
                if len(selected_tugs) <= max_vessels:
                    # Final check: can the earlier arrivals wait for the latest_start?
                    # (In this model, start time tau_s is shared by all tugboats k serving s)
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_start
                    ), algorithm_data
                break
            
            if len(selected_tugs) >= max_vessels:
                break

    return None, algorithm_data
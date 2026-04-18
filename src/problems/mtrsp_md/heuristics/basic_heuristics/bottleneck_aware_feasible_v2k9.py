import random
from typing import List, Dict, Union, Tuple

def bottleneck_aware_feasible_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An improved greedy heuristic that prioritizes bottleneck tasks while strictly 
    enforcing fuel, base capacity, and return-to-origin constraints.
    """
    
    # 1. Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    current_sol = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Pre-calculate Base Usage (Constraint C7/C8)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if route:
            base_usage[tug_base_map[k]] += 1

    # 3. Identify uncompleted tasks and calculate bottleneck scores
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Bottleneck: High HP demand and tight time windows
        score = task_min_hp[idx] / (tw_width + 0.1)
        task_scores.append((t_id, score))
    
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 4. Greedy search for a feasible assignment
    for task_id, _ in task_scores:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            base_idx = abs(home_base) - 1
            
            # Check Base Departure Capacity (C7) if tugboat is starting fresh
            route = current_sol.routes[k]
            if not route and base_usage[home_base] >= base_capacity[base_idx]:
                continue
                
            # Calculate current state (location, time, fuel used)
            curr_fuel_used = 0.0
            if not route:
                curr_loc = str(home_base)
                curr_time = 0.0
            else:
                # Reconstruct fuel and time from existing route
                path = [str(home_base)] + [str(tid) for tid in route]
                temp_time = 0.0
                for i in range(len(path)-1):
                    # Travel to task
                    leg_time = time_matrix.get(f"{path[i]}_{path[i+1]}", 9999)
                    temp_time += leg_time
                    # Fuel for travel
                    curr_fuel_used += leg_time * tugboat_beta[k] * tugboat_hp[k]
                    # Service
                    task_node = int(path[i+1])
                    start_t = current_sol.task_start_times[task_node]
                    duration = task_service_time[task_node-1]
                    temp_time = start_t + duration
                    curr_fuel_used += duration * tugboat_alpha[k] * tugboat_hp[k]
                curr_loc = str(route[-1])
                curr_time = temp_time

            # Check reachability and feasibility for the NEW task
            travel_key = f"{curr_loc}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            
            if arrival_time > task_tw_upper[t_idx]: continue
            
            actual_start = max(arrival_time, task_tw_lower[t_idx])
            finish_time = actual_start + task_service_time[t_idx]
            
            # Check Return to Base (Time and Fuel) - CRITICAL for feasibility
            # Destination node mapping: n - b
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            if finish_time + return_travel_time > planning_horizon: continue
            
            # Calculate total fuel including this task and the return trip
            fuel_this_task = (travel_time * tugboat_beta[k] * tugboat_hp[k]) + \
                             (task_service_time[t_idx] * tugboat_alpha[k] * tugboat_hp[k])
            fuel_return = return_travel_time * tugboat_beta[k] * tugboat_hp[k]
            
            if curr_fuel_used + fuel_this_task + fuel_return <= tugboat_fuel_cap[k]:
                candidates.append({
                    'id': k,
                    'arrival': actual_start,
                    'hp': tugboat_hp[k]
                })
        
        # Sort candidates by arrival time to minimize idle time
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        group_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            group_start_time = max(group_start_time, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final check: can all tugs in group start at the LATEST arrival time?
                    # Since we sorted by arrival and checked TW upper, group_start_time is safe.
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=group_start_time
                    ), algorithm_data
                else:
                    # Too many tugs needed, try next task
                    break
                    
    return None, algorithm_data
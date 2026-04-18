import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_collaboration_f7v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic for MTRSP-MB focusing on feasibility:
    1. Comprehensive Fuel Check: Tracks cumulative fuel consumption.
    2. Base Capacity Check: Monitors delta_b constraints.
    3. Collaborative Logic: Ensures HP requirements are met without violating constraints.
    4. Return-to-Base Verification: Ensures every tugboat can return within the planning horizon and fuel limit.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_max = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    sol = problem_state['current_solution']
    
    # 1. Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Track current base usage (C7/C8)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if sol.routes[k]:
            base_usage[tug_base[k]] += 1

    # 3. Calculate current state for each tugboat (Location, Time, Fuel Consumed)
    tug_times = [0.0] * num_tugboats
    tug_locs = [tug_base[k] for k in range(num_tugboats)]
    tug_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = sol.routes[k]
        curr_loc = tug_base[k]
        curr_time = 0.0
        curr_fuel = 0.0
        
        for t_id in route:
            t_idx = t_id - 1
            # Travel to task
            travel_key = f"{curr_loc}_{t_id}"
            t_travel = time_matrix.get(travel_key, 0.0)
            arrival = max(curr_time + t_travel, task_tw_lower[t_idx])
            
            # Fuel for travel
            curr_fuel += t_travel * tug_beta[k] * tug_hp[k]
            # Fuel for service
            curr_fuel += task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            
            curr_time = arrival + task_duration[t_idx]
            curr_loc = t_id
            
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc
        tug_fuel_used[k] = curr_fuel

    # 4. Rank tasks by Bottleneck Score
    def get_bottleneck_score(t_id):
        idx = t_id - 1
        window = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        return task_min_hp[idx] / window

    uncompleted_tasks.sort(key=get_bottleneck_score, reverse=True)

    # 5. Greedy Assignment with strict Feasibility
    from AppendTaskOperator import AppendTaskOperator # Ensure import context

    for t_id in uncompleted_tasks:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            # Check Base Capacity (C7) if tugboat is not yet used
            if not sol.routes[k] and base_usage[tug_base[k]] >= base_capacity[abs(tug_base[k])-1]:
                continue
                
            # Time Feasibility (C10, C12, C13)
            curr_loc = tug_locs[k]
            travel_key = f"{curr_loc}_{t_id}"
            t_travel = time_matrix.get(travel_key, 1e6)
            arrival = max(tug_times[k] + t_travel, task_tw_lower[t_idx])
            
            if arrival > task_tw_upper[t_idx]:
                continue
            
            # Planning Horizon (C11)
            if arrival + task_duration[t_idx] > planning_horizon:
                continue
                
            # Fuel and Return Feasibility (C4, C14)
            home_base = tug_base[k]
            dest_node = num_tasks + abs(home_base)
            return_key = f"{t_id}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            
            # Total fuel if this task is added
            added_travel_fuel = t_travel * tug_beta[k] * tug_hp[k]
            service_fuel = task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            return_fuel = t_return * tug_beta[k] * tug_hp[k]
            total_fuel_estimate = tug_fuel_used[k] + added_travel_fuel + service_fuel + return_fuel
            
            if total_fuel_estimate <= tug_fuel_max[k] and (arrival + task_duration[t_idx] + t_return) <= planning_horizon:
                candidates.append({
                    'id': k,
                    'arrival': arrival,
                    'hp': tug_hp[k],
                    'fuel_impact': added_travel_fuel + service_fuel
                })
        
        # Collaborative Selection
        if not candidates:
            continue
            
        # Sort by arrival time then efficiency
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        selected_ids = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_ids.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_ids) <= max_vessels:
                    # Final check: can everyone in the group still make the latest_start?
                    # Since latest_start >= individual arrivals, this is usually True, 
                    # but we must ensure we don't violate TW Upper.
                    if latest_start <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=t_id,
                            start_time=latest_start
                        ), algorithm_data
                break # Cannot meet HP or too many vessels, move to next task

    return None, algorithm_data
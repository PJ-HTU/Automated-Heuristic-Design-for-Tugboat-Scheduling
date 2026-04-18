import math
from typing import List, Dict, Union, Tuple

def fixed_greedy_collaborative_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic for MTRSP-MB that prioritizes feasibility.
    Fixes: Base capacity tracking, Planning horizon limits, and Fuel capacity verification.
    """
    from copy import deepcopy

    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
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

    # Sort tasks by tightness (Latest start time) and then by scale (HP)
    uncompleted_tasks.sort(key=lambda x: (task_tw_upper[x-1], -task_min_hp[x-1]))

    # 3. Track current tugboat states and Base usage
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [0] * num_tugboats # 0 will represent base origin
    tugboat_fuel_spent = [0.0] * num_tugboats
    base_usage = {} # base_id -> count

    for k in range(num_tugboats):
        b_id = tug_base_map[k]
        route = current_sol.routes[k]
        
        # Calculate current fuel and time for tugboat k
        if not route:
            tugboat_times[k] = 0.0
            tugboat_locs[k] = b_id # Negative integer
        else:
            # Mark base as used
            base_usage[b_id] = base_usage.get(b_id, 0) + 1
            
            curr_time = 0.0
            curr_fuel = 0.0
            prev_loc = b_id
            
            for task in route:
                # Travel to task
                travel_key = f"{prev_loc}_{task}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * beta[k] * tug_hp[k]
                
                # Start task
                start_t = current_sol.task_start_times[task]
                curr_time = start_t + task_service_time[task-1]
                
                # Service fuel
                curr_fuel += task_service_time[task-1] * alpha[k] * tug_hp[k]
                prev_loc = task
            
            tugboat_times[k] = curr_time
            tugboat_locs[k] = prev_loc
            tugboat_fuel_spent[k] = curr_fuel

    # 4. Try to assign tasks
    from .operators import AppendTaskOperator

    for task_id in uncompleted_tasks:
        req_hp = task_min_hp[task_id-1]
        max_v = task_max_tugs[task_id-1]
        t_early = task_tw_lower[task_id-1]
        t_late = task_tw_upper[task_id-1]
        t_dur = task_service_time[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            b_id = tug_base_map[k]
            
            # Constraint C7: Base Departure Capacity
            if not current_sol.routes[k]:
                # Tugboat is currently at base, check if base can dispatch more
                # In our model, base indices are -1, -2... base_capacity is 0-indexed
                b_idx = abs(b_id) - 1
                if base_usage.get(b_id, 0) >= base_capacity[b_idx]:
                    continue

            # Calculate arrival
            travel_key = f"{tugboat_locs[k]}_{task_id}"
            if travel_key not in time_matrix: continue
            
            t_travel = time_matrix[travel_key]
            arrival = tugboat_times[k] + t_travel
            
            if arrival > t_late: continue
            
            # Check feasibility of returning to base (Constraint C4 & C11)
            dest_node = num_tasks + abs(b_id)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            
            t_return = time_matrix[return_key]
            earliest_start = max(arrival, t_early)
            
            if earliest_start + t_dur + t_return > planning_horizon:
                continue
            
            # Fuel check (Constraint C14)
            fuel_to_task = t_travel * beta[k] * tug_hp[k]
            fuel_service = t_dur * alpha[k] * tug_hp[k]
            fuel_back = t_return * beta[k] * tug_hp[k]
            
            if tugboat_fuel_spent[k] + fuel_to_task + fuel_service + fuel_back > fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'arrival': arrival,
                'hp': tug_hp[k],
                'start_poss': earliest_start
            })

        # Sort by earliest start time to minimize delay
        candidates.sort(key=lambda x: x['start_poss'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_v:
                    final_start = max(latest_arrival, t_early)
                    # Double check final_start against t_late for the group
                    if final_start <= t_late:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=final_start
                        ), algorithm_data
                break
            if len(selected_tugs) >= max_v:
                break

    return None, algorithm_data
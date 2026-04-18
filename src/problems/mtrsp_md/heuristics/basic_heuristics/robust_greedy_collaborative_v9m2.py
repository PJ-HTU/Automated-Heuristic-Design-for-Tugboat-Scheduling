import math
from typing import List, Dict, Union, Tuple

def robust_greedy_collaborative_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that ensures feasibility by checking:
    1. Time window constraints (earliest and latest start).
    2. Collaborative horsepower and vessel count requirements.
    3. Fuel capacity (Travel to + Service + Travel back to base).
    4. Planning horizon (including the return trip to base).
    5. Base dispatch capacity limits.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate tugboat current states
    # State: {id: (last_node, available_time, accumulated_fuel)}
    tug_states = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base_map[k] # Node index -1, -2...
        
        if not route:
            tug_states[k] = (home_base, 0.0, 0.0)
        else:
            acc_fuel = 0.0
            prev_node = home_base
            curr_time = 0.0
            
            # Reconstruct fuel and time for the current route to ensure accuracy
            for task in route:
                t_idx = task - 1
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{task}", 0.0)
                acc_fuel += travel_time * tug_beta[k] * tug_hp[k]
                
                # Service task
                start_t = current_sol.task_start_times[task]
                acc_fuel += task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
                
                curr_time = start_t + task_duration[t_idx]
                prev_node = task
            
            tug_states[k] = (prev_node, curr_time, acc_fuel)

    # 4. Task Selection: Prioritize tight time windows and high HP
    def get_task_priority(tid):
        idx = tid - 1
        window = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        return task_min_hp[idx] / window

    uncompleted_tasks.sort(key=get_task_priority, reverse=True)

    # 5. Search for feasible assignment
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        min_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        potential_tugs = []
        for k, (last_node, avail_t, fuel_used) in tug_states.items():
            home_base = tug_base_map[k]
            dest_node = num_tasks + abs(home_base) # Formula: n - b, where b is negative
            
            # A. Time Feasibility
            travel_to_key = f"{last_node}_{task_id}"
            if travel_to_key not in time_matrix: continue
            
            travel_to_t = time_matrix[travel_to_key]
            arrival_t = avail_t + travel_to_t
            earliest_possible_start = max(arrival_t, task_tw_lower[t_idx])
            
            if earliest_possible_start > task_tw_upper[t_idx]: continue
            
            # B. Return-to-Base Feasibility (Time)
            finish_t = earliest_possible_start + task_duration[t_idx]
            travel_back_key = f"{task_id}_{dest_node}"
            if travel_back_key not in time_matrix: continue
            
            travel_back_t = time_matrix[travel_back_key]
            if finish_t + travel_back_t > planning_horizon: continue
            
            # C. Fuel Feasibility
            fuel_to = travel_to_t * tug_beta[k] * tug_hp[k]
            fuel_service = task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_back = travel_back_t * tug_beta[k] * tug_hp[k]
            
            if fuel_used + fuel_to + fuel_service + fuel_back > tug_fuel_cap[k]: continue
            
            # D. Base Capacity (Only if starting fresh)
            if not current_sol.routes[k]:
                base_idx = abs(home_base) - 1
                active_from_base = sum(1 for r_idx, r in enumerate(current_sol.routes) 
                                     if r and tug_base_map[r_idx] == home_base)
                if active_from_base + 1 > base_cap[base_idx]:
                    continue
            
            # If all passed, tug is a candidate
            # Cost = arrival time + idle time (to minimize delay)
            potential_tugs.append({
                'id': k,
                'start_t': earliest_possible_start,
                'cost': earliest_possible_start - avail_t
            })
            
        if not potential_tugs:
            continue
            
        # Sort by cost and try to satisfy HP
        potential_tugs.sort(key=lambda x: x['cost'])
        
        selected_ids = []
        current_hp = 0.0
        max_start_t = 0.0
        
        for tug_info in potential_tugs:
            selected_ids.append(tug_info['id'])
            current_hp += tug_hp[tug_info['id']]
            max_start_t = max(max_start_t, tug_info['start_t'])
            
            if current_hp >= min_hp:
                if len(selected_ids) <= max_vessels:
                    # Final check: Does the sync start time break fuel/time for anyone?
                    # Since max_start_t >= individual start_t, we only need to check fuel/horizon again
                    all_feasible = True
                    for sid in selected_ids:
                        home_b = tug_base_map[sid]
                        dest_n = num_tasks + abs(home_b)
                        travel_back_t = time_matrix[f"{task_id}_{dest_n}"]
                        if max_start_t + task_duration[t_idx] + travel_back_t > planning_horizon:
                            all_feasible = False; break
                    
                    if all_feasible:
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=task_id,
                            start_time=max_start_t
                        ), algorithm_data
                break # Cannot add more to this task if HP met or vessels exceeded

    return None, algorithm_data
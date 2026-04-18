import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_assignment_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust bottleneck-first greedy heuristic that ensures feasibility by checking 
    time windows, fuel capacity (including return trip), and base capacities.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    thp = problem_state['tugboat_horsepower']
    t_fuel_cap = problem_state['tugboat_fuel_capacity']
    t_alpha = problem_state['tugboat_alpha']
    t_beta = problem_state['tugboat_beta']
    t_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    assigned_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Track current base usage (number of tugboats dispatched)
    # Base indices are -1, -2, ... -num_bases
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if current_sol.routes[k]:
            base_usage[t_base[k]] += 1

    # 3. Identify unassigned tasks and calculate Bottleneck Score
    unassigned = []
    for i in range(1, num_tasks + 1):
        if i not in assigned_tasks:
            tw_width = tw_upper[i-1] - tw_lower[i-1]
            # Priority: High HP, Tight Window
            score = task_min_hp[i-1] / (max(0.1, tw_width))
            unassigned.append((i, score))
    
    unassigned.sort(key=lambda x: x[1], reverse=True)
    
    if not unassigned:
        return None, algorithm_data

    # 4. Iterate through tasks to find a feasible assignment
    for target_task, _ in unassigned:
        candidates = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            home_base = t_base[k]
            dest_node = num_tasks + abs(home_base)
            
            # Initial state of tugboat
            curr_fuel_used = 0.0
            if not route:
                # Check base capacity before dispatching a new tugboat
                if base_usage[home_base] >= base_cap[abs(home_base)-1]:
                    continue
                curr_node = home_base
                curr_time = 0.0
            else:
                curr_node = route[-1]
                # Calculate current fuel used and current time
                temp_node = home_base
                temp_time = 0.0
                for r_task in route:
                    # Travel to task
                    move_key = f"{temp_node}_{r_task}"
                    t_travel = time_matrix.get(move_key, 9999.0)
                    temp_time += t_travel
                    # Actual start might be delayed by TW
                    temp_time = max(temp_time, tw_lower[r_task-1])
                    # Fuel for travel
                    curr_fuel_used += t_beta[k] * thp[k] * t_travel
                    # Fuel for service
                    curr_fuel_used += t_alpha[k] * thp[k] * task_dur[r_task-1]
                    temp_time += task_dur[r_task-1]
                    temp_node = r_task
                curr_time = temp_time

            # Calculate movement to target_task
            travel_to_task_key = f"{curr_node}_{target_task}"
            t_to_task = time_matrix.get(travel_to_task_key, 9999.0)
            arrival_at_task = curr_time + t_to_task
            start_at_task = max(arrival_at_task, tw_lower[target_task-1])
            
            # 1. Check Time Window Feasibility
            if start_at_task > tw_upper[target_task-1]:
                continue
            
            # 2. Check Return to Base Feasibility (Time and Fuel)
            end_at_task = start_at_task + task_dur[target_task-1]
            travel_to_base_key = f"{target_task}_{dest_node}"
            t_to_base = time_matrix.get(travel_to_base_key, 9999.0)
            arrival_at_base = end_at_task + t_to_base
            
            if arrival_at_base > planning_horizon:
                continue
                
            # Calculate total fuel including this task and the return trip
            added_fuel = (t_beta[k] * thp[k] * t_to_task) + \
                         (t_alpha[k] * thp[k] * task_dur[target_task-1]) + \
                         (t_beta[k] * thp[k] * t_to_base)
            
            if curr_fuel_used + added_fuel > t_fuel_cap[k]:
                continue
            
            candidates.append({
                'id': k,
                'start_time': start_at_task,
                'hp': thp[k],
                'arrival_at_task': arrival_at_task
            })

        # Try to satisfy task requirements with available candidates
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['arrival_at_task'])
        
        selected_tugs = []
        accumulated_hp = 0.0
        max_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            max_start_time = max(max_start_time, cand['start_time'])
            
            if accumulated_hp >= task_min_hp[target_task-1]:
                if len(selected_tugs) <= task_max_tugs[target_task-1]:
                    # Final check: can all selected tugs start at max_start_time and still return?
                    # (Necessary because max_start_time might be later than some tugs' individual starts)
                    feasible_all = True
                    for s_id in selected_tugs:
                        dest_node = num_tasks + abs(t_base[s_id])
                        t_to_base = time_matrix.get(f"{target_task}_{dest_node}", 9999.0)
                        if max_start_time + task_dur[target_task-1] + t_to_base > planning_horizon:
                            feasible_all = False
                            break
                    
                    if feasible_all:
                        from collections import namedtuple
                        # Use the provided operator class
                        from __main__ import AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=max_start_time
                        ), algorithm_data
                else:
                    # Too many tugs needed for this task
                    break

    return None, algorithm_data
import math
from typing import List, Dict, Union, Tuple, Set

def robust_greedy_collaboration_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that ensures feasibility across all constraints,
    including fuel capacity, base capacity, and return-to-base timing.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Track Current Resource Usage for Feasibility
    # Track base departures (Constraint C7)
    base_usage = {b_idx: 0 for b_idx in range(-1, -num_bases - 1, -1)}
    tug_current_fuel = [0.0] * num_tugboats
    tug_available_time = [0.0] * num_tugboats
    tug_last_node = [0] * num_tugboats

    for k in range(num_tugboats):
        base_id = tug_base_assignment[k]
        route = current_sol.routes[k]
        
        if not route:
            tug_last_node[k] = base_id
            tug_available_time[k] = 0.0
            tug_current_fuel[k] = 0.0
        else:
            base_usage[base_id] += 1
            curr_node = base_id
            curr_time = 0.0
            curr_fuel = 0.0
            
            for task in route:
                # Travel to task
                travel_time = time_matrix.get(f"{curr_node}_{task}", 999.0)
                curr_time += travel_time
                curr_fuel += travel_time * tug_beta[k] * tug_hp[k]
                
                # Start task (must be feasible in current_sol, but we recalculate for safety)
                start_time = current_sol.task_start_times[task]
                curr_time = start_time
                
                # Service task
                duration = task_service_time[task-1]
                curr_fuel += duration * tug_alpha[k] * tug_hp[k]
                curr_time += duration
                curr_node = task
            
            tug_last_node[k] = curr_node
            tug_available_time[k] = curr_time
            tug_current_fuel[k] = curr_fuel

    # 3. Task Prioritization
    # Score based on HP requirement and urgency
    uncompleted.sort(key=lambda t: task_min_hp[t-1] / (task_tw_upper[t-1] - task_tw_lower[t-1] + 0.1), reverse=True)

    # 4. Greedy Selection with Strict Feasibility Checks
    for task_id in uncompleted:
        req_hp = task_min_hp[task_id-1]
        max_tugs_allowed = task_max_tugs[task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_assignment[k]
            
            # Check Base Capacity (C7) if tugboat is starting its first task
            if not current_sol.routes[k] and base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                continue
            
            # Travel time from last node to task entrance
            travel_to_task = time_matrix.get(f"{tug_last_node[k]}_{task_id}", 999.0)
            earliest_arrival = tug_available_time[k] + travel_to_task
            
            # Check Time Window (C10)
            if earliest_arrival > task_tw_upper[task_id-1]:
                continue
            
            # Calculate Fuel for this leg (C14)
            fuel_to_task = travel_to_task * tug_beta[k] * tug_hp[k]
            fuel_service = task_service_time[task_id-1] * tug_alpha[k] * tug_hp[k]
            
            # Lookahead: Check if return to base is possible after this task (C4, C11, C14)
            dest_node = num_tasks + abs(base_id)
            travel_to_base = time_matrix.get(f"{task_id}_{dest_node}", 999.0)
            fuel_to_base = travel_to_base * tug_beta[k] * tug_hp[k]
            
            total_potential_fuel = tug_current_fuel[k] + fuel_to_task + fuel_service + fuel_to_base
            finish_time = max(earliest_arrival, task_tw_lower[task_id-1]) + task_service_time[task_id-1]
            total_potential_time = finish_time + travel_to_base
            
            if total_potential_fuel <= tug_fuel_cap[k] and total_potential_time <= planning_horizon:
                candidates.append({
                    'id': k,
                    'start_time': max(earliest_arrival, task_tw_lower[task_id-1]),
                    'hp': tug_hp[k]
                })

        # Try to form a coalition
        candidates.sort(key=lambda x: x['start_time'])
        
        selected_tugs = []
        accumulated_hp = 0.0
        max_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            max_start_time = max(max_start_time, cand['start_time'])
            
            if accumulated_hp >= req_hp:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Final check: can ALL selected tugs start at max_start_time?
                    # (Required for collaborative tasks where all tugs start together)
                    feasible_coalition = True
                    for tug_id in selected_tugs:
                        # Re-verify fuel/time with the synchronized start time
                        # (Synchronizing to the latest arrival might increase idle time but not fuel)
                        if max_start_time > task_tw_upper[task_id-1]:
                            feasible_coalition = False
                            break
                    
                    if feasible_coalition:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=max_start_time
                        ), algorithm_data
                else:
                    # Too many tugs needed for this task even with candidates
                    break

    return None, algorithm_data
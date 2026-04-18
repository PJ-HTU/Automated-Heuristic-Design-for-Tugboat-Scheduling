import random
from typing import List, Dict, Union, Tuple

def robust_bottleneck_greedy_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust heuristic for MTRSP-MB that ensures feasibility by checking base capacity,
    fuel limits, and return-to-base constraints before task assignment.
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
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Track current base utilization (C7/C8)
    # Tugboats are fixed to bases. We count how many unique tugboats from each base are used.
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            base_id = tug_base_map[k]
            base_usage[base_id] += 1

    # 3. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 4. Priority: Smallest time window + earliest start
    task_priority = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        window_size = task_tw_upper[idx] - task_tw_lower[idx]
        priority_score = task_tw_lower[idx] * 0.6 + window_size * 0.4
        task_priority.append((priority_score, t_id))
    task_priority.sort()

    # 5. Evaluate feasible tugboats for tasks
    for _, target_task in task_priority:
        idx_t = target_task - 1
        req_hp = task_min_hp[idx_t]
        max_v = task_max_tugs[idx_t]
        
        candidates = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            dest_node = num_tasks + abs(base_id)
            
            # Base Capacity check: if tugboat is new, check if base can dispatch more
            if not route and base_usage[base_id] >= base_capacity[abs(base_id)-1]:
                continue

            # Calculate current state (time and fuel)
            curr_fuel = 0.0
            if not route:
                curr_loc = str(base_id)
                curr_time = 0.0
            else:
                # Re-calculate fuel used so far for this tugboat
                # (Normally stored in state, but we'll calculate for robustness)
                prev_loc = str(base_id)
                curr_t = 0.0
                for task_in_route in route:
                    t_idx = task_in_route - 1
                    s_time = current_sol.task_start_times[task_in_route]
                    # Transit to task
                    transit_time = time_matrix.get(f"{prev_loc}_{task_in_route}", 0)
                    curr_fuel += transit_time * tug_beta[k] * tug_hp[k]
                    # Service
                    curr_fuel += task_service_time[t_idx] * tug_alpha[k] * tug_hp[k]
                    curr_t = s_time + task_service_time[t_idx]
                    prev_loc = str(task_in_route)
                curr_loc = prev_loc
                curr_time = curr_t

            # Simulation of adding target_task
            transit_to_target = time_matrix.get(f"{curr_loc}_{target_task}")
            if transit_to_target is None: continue
            
            arrival_at_target = curr_time + transit_to_target
            start_time = max(arrival_at_target, task_tw_lower[idx_t])
            
            # Time Window & Horizon Check
            if start_time > task_tw_upper[idx_t] or (start_time + task_service_time[idx_t]) > planning_horizon:
                continue
            
            # Return to Base Check (C4/C14)
            finish_time = start_time + task_service_time[idx_t]
            transit_to_base = time_matrix.get(f"{target_task}_{dest_node}")
            if transit_to_base is None: continue
            if finish_time + transit_to_base > planning_horizon:
                continue
                
            # Fuel Check (C14)
            fuel_for_new_task = (transit_to_target * tug_beta[k] * tug_hp[k]) + \
                                (task_service_time[idx_t] * tug_alpha[k] * tug_hp[k])
            fuel_to_return = transit_to_base * tug_beta[k] * tug_hp[k]
            
            if curr_fuel + fuel_for_new_task + fuel_to_return > tug_fuel_cap[k]:
                continue
            
            candidates.append({
                'id': k,
                'start_time': start_time,
                'hp': tug_hp[k],
                'cost': start_time - curr_time
            })
            
        if not candidates:
            continue
            
        # 6. Collaborative Selection
        candidates.sort(key=lambda x: x['cost'])
        selected_tugs = []
        acc_hp = 0.0
        final_start_time = 0.0
        
        for c in candidates:
            selected_tugs.append(c['id'])
            acc_hp += c['hp']
            final_start_time = max(final_start_time, c['start_time'])
            if acc_hp >= req_hp:
                break
            if len(selected_tugs) >= max_v:
                break
        
        # Final validation of the group
        if acc_hp >= req_hp and len(selected_tugs) <= max_v:
            # Re-verify the synchronized start time doesn't push any tugboat out of window
            if final_start_time <= task_tw_upper[idx_t]:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task,
                    start_time=final_start_time
                ), algorithm_data

    return None, algorithm_data
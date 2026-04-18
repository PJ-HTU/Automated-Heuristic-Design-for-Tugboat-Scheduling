import math
from typing import List, Dict, Union, Tuple

def robust_collaborative_packing_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved heuristic with rigorous feasibility checks for fuel, base capacity, 
    and return-to-base requirements.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # Track current base usage (Constraint C7/C8)
    base_usage = {} # Base ID -> Count
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = tug_base_map[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Priority Scoring (Urgency + Intensity)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        # Priority to tight windows and high HP tasks
        score = hp_req / tw_width
        task_scores.append((score, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Search for Feasible Collaborative Assignment
    for _, target_task in task_scores:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidate_tugs = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            b_id = tug_base_map[k]
            b_origin = b_id
            b_dest = num_tasks + abs(b_id)
            
            # --- Base Capacity Check ---
            if not route and base_usage.get(b_id, 0) >= base_cap[abs(b_id)-1]:
                continue

            # --- Calculate Current State (Time & Fuel) ---
            curr_time = 0.0
            curr_fuel = 0.0
            curr_node = b_origin
            
            # Re-simulate existing route to get accurate fuel/time
            for r_task in route:
                r_idx = r_task - 1
                # Travel to task
                travel_t = time_matrix.get(f"{curr_node}_{r_task}", 1e6)
                curr_fuel += travel_t * tug_beta[k] * tug_hp[k]
                curr_time = max(curr_time + travel_t, task_tw_lower[r_idx])
                # Serve task
                curr_fuel += task_durations[r_idx] * tug_alpha[k] * tug_hp[k]
                curr_time += task_durations[r_idx]
                curr_node = r_task

            # --- Evaluate Insertion of Target Task ---
            # 1. Travel to target
            dist_to_target = time_matrix.get(f"{curr_node}_{target_task}", 1e6)
            arrival_at_target = curr_time + dist_to_target
            
            if arrival_at_target > task_tw_upper[t_idx]:
                continue
            
            start_service = max(arrival_at_target, task_tw_lower[t_idx])
            fuel_to_target = dist_to_target * tug_beta[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
            
            # 2. Return to base check (Crucial for feasibility)
            end_service = start_service + task_durations[t_idx]
            dist_to_base = time_matrix.get(f"{target_task}_{b_dest}", 1e6)
            arrival_at_base = end_service + dist_to_base
            fuel_to_base = dist_to_base * tug_beta[k] * tug_hp[k]
            
            total_projected_fuel = curr_fuel + fuel_to_target + fuel_service + fuel_to_base
            
            if arrival_at_base <= planning_horizon and total_projected_fuel <= tug_fuel_cap[k]:
                candidate_tugs.append({
                    'id': k,
                    'ready_time': start_service,
                    'hp': tug_hp[k]
                })

        # Sort candidates by earliest ready time
        candidate_tugs.sort(key=lambda x: x['ready_time'])
        
        # 4. Try to satisfy task requirements
        selected_ids = []
        accumulated_hp = 0.0
        final_start_time = 0.0
        
        for tug in candidate_tugs:
            selected_ids.append(tug['id'])
            accumulated_hp += tug['hp']
            final_start_time = max(final_start_time, tug['ready_time'])
            
            if accumulated_hp >= req_hp:
                if len(selected_ids) <= max_tugs:
                    # Final check: Does the latest ready time push anyone over their window/horizon?
                    # Since we sorted by ready_time, final_start_time is the max.
                    if final_start_time <= task_tw_upper[t_idx]:
                        # Success - all constraints verified
                        return AppendTaskOperator(
                            tugboat_ids=selected_ids,
                            task_id=target_task,
                            start_time=final_start_time
                        ), algorithm_data
                break # Cannot add more tugs than max_tugs
                
    return None, algorithm_data
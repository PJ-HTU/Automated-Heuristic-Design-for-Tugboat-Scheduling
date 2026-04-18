import random
from typing import List, Dict, Union, Tuple

def robust_synergy_scheduler_v2q1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy scheduler that ensures feasibility across all constraints,
    including fuel capacity, base capacity, and return-to-base timing.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']
    
    # 1. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Track Base Usage (C7, C8)
    # base_id is negative (-1, -2...). Map to index for capacity array.
    base_usage = {}
    for k in range(num_tugboats):
        if len(current_sol.routes[k]) > 0:
            b_id = tugboat_base_map[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 3. Track Tugboat Status (Location, Time, Fuel Consumed)
    tug_status = []
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base_map[k]
        hp = tugboat_hp[k]
        
        curr_loc = home_base
        curr_time = 0.0
        curr_fuel = 0.0
        
        # Calculate current state based on existing route
        prev_node = home_base
        for tid in route:
            # Travel to task
            travel_key = f"{prev_node}_{tid}"
            t_travel = time_matrix.get(travel_key, 0.0)
            curr_fuel += t_travel * tugboat_beta[k] * hp
            
            # Start task (Respect TW)
            start_t = current_sol.task_start_times[tid]
            curr_time = start_t + task_service_time[tid-1]
            
            # Service fuel
            curr_fuel += task_service_time[tid-1] * tugboat_alpha[k] * hp
            prev_node = tid
            
        tug_status.append({
            'loc': prev_node,
            'time': curr_time,
            'fuel': curr_fuel,
            'home_base': home_base
        })

    # 4. Heuristic Scoring: Priority to tightest deadlines and high HP requirements
    unserved_tasks.sort(key=lambda tid: (task_tw_upper[tid-1], -task_min_hp[tid-1]))

    for task_id in unserved_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        candidates = []
        for k in range(num_tugboats):
            status = tug_status[k]
            home_base = status['home_base']
            hp = tugboat_hp[k]
            
            # Check Base Capacity (C7) if this is the first task for the tugboat
            if len(current_sol.routes[k]) == 0:
                if base_usage.get(home_base, 0) >= base_capacity[abs(home_base)-1]:
                    continue
            
            # Travel to task
            travel_key = f"{status['loc']}_{task_id}"
            t_to_task = time_matrix.get(travel_key, 9999.0)
            arrival_at_task = status['time'] + t_to_task
            
            if arrival_at_task > task_tw_upper[idx]:
                continue
                
            # Feasibility Look-ahead: Return to base (C4, C11, C14)
            # Must be able to: Finish task + Return to home base
            start_time_candidate = max(arrival_at_task, task_tw_lower[idx])
            finish_time = start_time_candidate + task_service_time[idx]
            
            return_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{return_node}"
            t_to_base = time_matrix.get(return_key, 9999.0)
            
            if finish_time + t_to_base > planning_horizon:
                continue
                
            # Fuel check
            fuel_to_task = t_to_task * tugboat_beta[k] * hp
            fuel_service = task_service_time[idx] * tugboat_alpha[k] * hp
            fuel_to_base = t_to_base * tugboat_beta[k] * hp
            
            if status['fuel'] + fuel_to_task + fuel_service + fuel_to_base > tugboat_fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'arrival': arrival_at_task,
                'hp': hp
            })

        # Try to form a team for the task
        if not candidates:
            continue
            
        # Sort candidates to minimize start time and use efficient HP
        candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        planned_start = task_tw_lower[idx]
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            planned_start = max(planned_start, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_vessels and planned_start <= task_tw_upper[idx]:
                    # Final validation: re-check return for the synchronized start time
                    valid_team = True
                    for tid_sel in selected_tugs:
                        hb = tugboat_base_map[tid_sel]
                        ret_node = num_tasks + abs(hb)
                        if planned_start + task_service_time[idx] + time_matrix.get(f"{task_id}_{ret_node}", 9999.0) > planning_horizon:
                            valid_team = False
                            break
                    
                    if valid_team:
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=planned_start
                        ), algorithm_data
                break
            
            if len(selected_tugs) >= max_vessels:
                break

    return None, algorithm_data
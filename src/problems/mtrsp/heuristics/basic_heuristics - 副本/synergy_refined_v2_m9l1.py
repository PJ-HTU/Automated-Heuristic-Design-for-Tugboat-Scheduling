from src.problems.mtrsp.components import *
import numpy as np

def synergy_refined_v2_m9l1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Refined Collaborative Synergy heuristic.
    Ensures absolute feasibility by checking:
    1. Time Window (a_s, b_s)
    2. Planning Horizon (T_max) including return to depot
    3. Exact Fuel Capacity (F_max) including service and return journey
    4. Horsepower and Tugboat Count constraints
    """
    
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract parameters
    num_tugboats = problem_state['num_tugboats']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    time_matrix = problem_state['time_matrix']
    t_max = problem_state['planning_horizon']
    num_tasks = problem_state['num_tasks']
    depot_node = str(num_tasks + 1)

    best_candidate = None
    best_score = float('inf')

    for task_id in unassigned_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        s_time = task_service_time[idx]
        
        candidates = []
        for k in range(num_tugboats):
            # 1. Arrival and Start Time Check
            arrival_time = compute_arrival_time(k, task_id)
            start_time = max(arrival_time, task_tw_lower[idx])
            
            if start_time > task_tw_upper[idx]:
                continue
            
            # 2. Planning Horizon Check (Task End + Return to Depot)
            end_time = start_time + s_time
            return_key = f"{task_id}_{depot_node}"
            return_travel_time = time_matrix.get(return_key, 0.0)
            
            if end_time + return_travel_time > t_max:
                continue
                
            # 3. Precise Fuel Check
            # Current fuel + Service fuel + Return travel fuel (must be feasible after adding this task)
            current_fuel = get_fuel_used(k)
            # Note: get_fuel_used already includes return from previous last task. 
            # We must subtract that old return and add: travel to new task + service + new return.
            tug_state = get_tugboat_state(k)
            last_task = tug_state['current_location']
            
            old_return_time = time_matrix.get(f"{last_task}_{depot_node}", 0.0) if last_task != 0 else 0.0
            travel_to_task_time = time_matrix.get(f"{last_task}_{task_id}", 0.0) if last_task != 0 else time_matrix.get(f"0_{task_id}", 0.0)
            
            added_fuel = (tug_beta[k] * tug_hp[k] * travel_to_task_time) + \
                         (tug_alpha[k] * tug_hp[k] * s_time) + \
                         (tug_beta[k] * tug_hp[k] * return_travel_time)
            
            # Subtract fuel for the return trip from the previous location
            fuel_reduction = (tug_beta[k] * tug_hp[k] * old_return_time)
            
            if (current_fuel - fuel_reduction + added_fuel) > tug_fuel_cap[k]:
                continue
                
            candidates.append({
                'id': k,
                'start': start_time,
                'hp': tug_hp[k],
                'arrival': arrival_time
            })
            
        if not candidates:
            continue
            
        # Sort by arrival time to minimize waiting/idle time
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        total_hp = 0.0
        final_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            total_hp += cand['hp']
            final_start_time = max(final_start_time, cand['start'])
            
            if total_hp >= req_hp:
                break
        
        # Final Feasibility Validation for the group
        if total_hp >= req_hp and len(selected_tugs) <= max_tugs:
            # Re-check start time against all selected tugs' windows (must be <= tw_upper)
            if final_start_time <= task_tw_upper[idx]:
                # Scoring: Priority to earlier tasks and lower HP waste
                hp_waste = total_hp - req_hp
                urgency = task_tw_lower[idx]
                # Delay relative to the earliest possible start of the group
                delay = final_start_time - task_tw_lower[idx]
                
                score = (urgency * 1.0) + (delay * 2.5) + (hp_waste / 200.0)
                
                if score < best_score:
                    best_score = score
                    best_candidate = {
                        'task_id': task_id,
                        'tugboat_ids': selected_tugs,
                        'start_time': final_start_time
                    }

    if best_candidate:
        return AppendTaskOperator(
            tugboat_ids=best_candidate['tugboat_ids'],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        ), algorithm_data

    return None, algorithm_data
from src.problems.mtrsp.components import *
import math

def robust_collaborative_priority_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A robust heuristic that prioritizes tasks with tight windows and collaborative requirements 
    while strictly enforcing fuel, time window, and planning horizon constraints.
    """
    
    # 1. Identify unassigned tasks
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract problem parameters
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    fuel_capacity = problem_state['tugboat_fuel_capacity']
    
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel = problem_state.get('get_tugboat_fuel_used')

    best_candidate = None
    min_score = float('inf')

    # 3. Evaluate each unassigned task
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        duration = task_service_time[t_idx]
        
        feasible_tugs_for_this_task = []
        
        for k in range(num_tugboats):
            # A. Timing Constraint (Arrival)
            arrival_time = compute_arrival_time(k, task_id)
            # Earliest possible start is either arrival or window opening
            potential_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Check if start is within window and completion is within horizon
            if potential_start > task_tw_upper[t_idx]:
                continue
            
            # B. Return to Depot Constraint (Node n+1)
            # Must be able to return to depot after the task within the planning horizon
            return_key = f"{task_id}_{num_tasks + 1}" if 'num_tasks' in locals() else f"{task_id}_{problem_state['num_tasks'] + 1}"
            return_travel_time = time_matrix.get(return_key, 0.0)
            
            if potential_start + duration + return_travel_time > planning_horizon:
                continue
                
            # C. Fuel Capacity Constraint
            current_fuel = get_tugboat_fuel(k)
            # Fuel for service
            service_fuel = tug_alpha[k] * tug_hp[k] * duration
            # Fuel for return trip (Transit)
            return_fuel = tug_beta[k] * tug_hp[k] * return_travel_time
            # Fuel for travel to task is already implicitly handled by the increment in get_tugboat_fuel
            # but we must ensure the total trip including return is safe
            total_projected_fuel = current_fuel + service_fuel + return_fuel
            
            if total_projected_fuel > fuel_capacity[k]:
                continue
                
            feasible_tugs_for_this_task.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tug_hp[k],
                'potential_start': potential_start
            })
            
        if not feasible_tugs_for_this_task:
            continue

        # Sort tugboats to find the most efficient combination (Earliest availability)
        feasible_tugs_for_this_task.sort(key=lambda x: x['potential_start'])
        
        selected_tugs = []
        combined_hp = 0.0
        final_start_time = 0.0
        
        for tug in feasible_tugs_for_this_task:
            selected_tugs.append(tug['id'])
            combined_hp += tug['hp']
            # All tugboats must start at the same time (the latest arrival among the group)
            final_start_time = max(final_start_time, tug['potential_start'])
            
            if combined_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Final Feasibility Validation for the group
        if combined_hp < min_hp_req or final_start_time > task_tw_upper[t_idx]:
            continue
            
        # D. Group-wide Horizon/Fuel check (since final_start_time might have shifted)
        group_valid = True
        for k_id in selected_tugs:
            return_key = f"{task_id}_{problem_state['num_tasks'] + 1}"
            r_time = time_matrix.get(return_key, 0.0)
            if final_start_time + duration + r_time > planning_horizon:
                group_valid = False
                break
        
        if not group_valid:
            continue

        # 4. Scoring Logic (Strategy: Tight Window + HP Efficiency)
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        hp_efficiency = combined_hp / min_hp_req if min_hp_req > 0 else 1.0
        
        # Lower score is better
        score = (tw_width * 10.0) + (final_start_time * 2.0) + (hp_efficiency * 5.0)
        
        if score < min_score:
            min_score = score
            best_candidate = {
                'task_id': task_id,
                'tugboat_ids': selected_tugs,
                'start_time': final_start_time
            }

    # 5. Execute best found operator
    if best_candidate:
        return AppendTaskOperator(
            tugboat_ids=best_candidate['tugboat_ids'],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        ), algorithm_data

    return None, algorithm_data
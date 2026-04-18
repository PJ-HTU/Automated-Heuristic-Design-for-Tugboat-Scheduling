from src.problems.mtrsp.components import *
import math

def robust_collaborative_greedy_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A robust greedy heuristic that prioritizes task feasibility and fuel capacity.
    Fixes feasibility issues by explicitly checking return-to-depot time and 
    precise fuel consumption before proposing an AppendTaskOperator.
    """
    
    # 1. Extract problem state and helper functions
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Heuristic Priority: Earliest Deadline First (Tightest Windows)
    critical_tasks = sorted(unassigned_tasks, key=lambda t: task_tw_upper[t-1])
    
    best_op = None

    for task_id in critical_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # 3. Evaluate Tugboat Feasibility
        # We need to find tugboats that can: 
        # a) Reach the task within time window
        # b) Have enough fuel for: current_route + travel_to_task + service + travel_to_depot
        # c) Return to depot before planning_horizon ends
        
        candidate_pool = []
        for k in range(problem_state['num_tugboats']):
            # Current state of the tugboat
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            curr_fuel = problem_state['get_tugboat_fuel_used'](k)
            
            # Travel from current location (exit of last task or depot) to task entrance
            loc_key = f"{curr_loc}_{task_id}"
            travel_time_to = time_matrix.get(loc_key, 1e6)
            arrival_time = curr_time + travel_time_to
            
            # Latest possible start time for this tugboat to be useful
            if arrival_time > task_tw_upper[idx]:
                continue
                
            # Calculate potential start time (cannot start before arrival or window open)
            start_time = max(arrival_time, task_tw_lower[idx])
            finish_time = start_time + task_durations[idx]
            
            # MUST check if tugboat can return to depot from task exit
            return_key = f"{task_id}_{num_tasks + 1}"
            travel_time_back = time_matrix.get(return_key, 1e6)
            
            if finish_time + travel_time_back > planning_horizon:
                continue
            
            # Precise Fuel Calculation for the proposed addition
            # 1. Travel to task
            fuel_to = tug_beta[k] * tug_hp[k] * travel_time_to
            # 2. Service
            fuel_service = tug_alpha[k] * tug_hp[k] * task_durations[idx]
            # 3. Travel back to depot (replaces the previous return fuel if any)
            fuel_back = tug_beta[k] * tug_hp[k] * travel_time_back
            
            # Calculate total fuel if this task is added (subtract old return fuel if route wasn't empty)
            # For simplicity and safety, we calculate: current_fuel_without_return + fuel_to + fuel_service + fuel_back
            if curr_loc == 0:
                total_projected_fuel = fuel_to + fuel_service + fuel_back
            else:
                # Get fuel used for the current route ending at curr_loc
                # We subtract the fuel used to return to depot from curr_loc and add the new segment
                old_return_key = f"{curr_loc}_{num_tasks + 1}"
                old_return_fuel = tug_beta[k] * tug_hp[k] * time_matrix.get(old_return_key, 0)
                total_projected_fuel = curr_fuel - old_return_fuel + fuel_to + fuel_service + fuel_back
                
            if total_projected_fuel <= tug_fuel_cap[k]:
                candidate_pool.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'fuel_impact': fuel_to + fuel_service # Marginal cost
                })
        
        if not candidate_pool:
            continue
            
        # 4. Selection Logic: Minimize surplus horsepower and then arrival time
        # Sort by arrival time to keep the schedule compact
        candidate_pool.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        accumulated_hp = 0.0
        final_start_time = task_tw_lower[idx]
        
        for cand in candidate_pool:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            final_start_time = max(final_start_time, cand['arrival'])
            
            if accumulated_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Final validation of the group
        if accumulated_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
            if final_start_time <= task_tw_upper[idx]:
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=final_start_time
                )
                break # Heuristic: take the first feasible critical task

    return best_op, algorithm_data
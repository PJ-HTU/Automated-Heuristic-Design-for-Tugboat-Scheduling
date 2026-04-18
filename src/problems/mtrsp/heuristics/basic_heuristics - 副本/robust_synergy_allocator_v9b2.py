from src.problems.mtrsp.components import Solution, AppendTaskOperator
import numpy as np

def robust_synergy_allocator_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Robust Synergy Allocator.
    Fixes feasibility issues by implementing precise fuel and time window checks,
    specifically ensuring the return trip to depot is feasible.
    """
    
    # 1. Extract Helper Functions and State
    get_unassigned_tasks = problem_state.get('get_unassigned_tasks')
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    # Input Parameters
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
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
    
    best_task_id = None
    best_tugboats = []
    best_start_time = float('inf')
    best_score = float('inf')

    # 2. Evaluate all unassigned tasks
    for task_id in unassigned:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        feasible_tugs_for_this_task = []
        
        for k in range(num_tugs):
            # A. Calculate Arrival and Ready Time
            arrival_at_task = compute_arrival_time(k, task_id, current_sol)
            ready_time = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Constraint: Must start before Time Window Upper
            if ready_time > task_tw_upper[t_idx]:
                continue
            
            # Constraint: Must finish within planning horizon
            finish_time = ready_time + duration
            # Time to return to depot from task exit
            return_key = f"{task_id}_{num_tasks + 1}"
            time_to_depot = time_matrix.get(return_key, 0.0)
            
            if finish_time + time_to_depot > planning_horizon:
                continue

            # B. Precise Fuel Calculation
            # 1. Fuel already spent
            # (Using a manual calculation here for precision and to include the new task)
            tug_state = get_tugboat_state(k, current_sol)
            curr_loc = tug_state['current_location']
            curr_time = tug_state['current_time']
            
            # Travel fuel: current position -> task entrance
            dist_key = f"{curr_loc}_{task_id}"
            travel_time = time_matrix.get(dist_key, 0.0)
            fuel_to_task = tug_beta[k] * tug_hp[k] * travel_time
            
            # Service fuel
            fuel_service = tug_alpha[k] * tug_hp[k] * duration
            
            # Return fuel (mandatory check for total route feasibility)
            fuel_return = tug_beta[k] * tug_hp[k] * time_to_depot
            
            # Total fuel if this task is added (approximate existing fuel + new)
            # We use the helper to get fuel spent on the existing route
            from src.problems.mtrsp.components import Solution
            def get_fuel(tid, sol):
                # Internal helper to avoid redundant code
                return problem_state['get_tugboat_fuel_used'](tid, sol)

            current_fuel_used = get_fuel(k, current_sol)
            
            # We must subtract the 'old' return fuel because the tug is now moving to a task instead of depot
            # But for simplicity and safety, we check: Current + ToTask + Service + Return
            total_projected_fuel = current_fuel_used + fuel_to_task + fuel_service + fuel_return
            
            if total_projected_fuel > tug_fuel_cap[k]:
                continue
                
            feasible_tugs_for_this_task.append({
                'id': k,
                'ready_time': ready_time,
                'arrival_time': arrival_at_task,
                'hp': tug_hp[k],
                'fuel_impact': fuel_to_task + fuel_service
            })
            
        if not feasible_tugs_for_this_task:
            continue
            
        # Sort by ready_time to minimize delays
        feasible_tugs_for_this_task.sort(key=lambda x: x['ready_time'])
        
        # 3. Synergy Selection (Group tugs with similar ready times)
        selected_tugs = []
        temp_hp = 0.0
        max_rt = 0.0
        
        for tug in feasible_tugs_for_this_task:
            selected_tugs.append(tug['id'])
            temp_hp += tug['hp']
            max_rt = max(max_rt, tug['ready_time'])
            
            if temp_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Final requirements check
        if temp_hp < min_hp_req or len(selected_tugs) > max_tugs_allowed:
            continue
            
        # 4. Scoring Logic
        # Priority: Early start time, minimal idle waiting, and efficient HP usage
        idle_time = sum(max_rt - t['arrival_time'] for t in feasible_tugs_for_this_task if t['id'] in selected_tugs)
        hp_overage = temp_hp - min_hp_req
        
        # Score calculation (lower is better)
        score = (max_rt * 500) + (idle_time * 50) + (hp_overage * 0.1)
        
        if score < best_score:
            best_score = score
            best_task_id = task_id
            best_tugboats = selected_tugs
            best_start_time = max_rt

    # 5. Return Operator
    if best_task_id is not None:
        return AppendTaskOperator(
            tugboat_ids=best_tugboats,
            task_id=best_task_id,
            start_time=best_start_time
        ), algorithm_data
    
    return None, algorithm_data
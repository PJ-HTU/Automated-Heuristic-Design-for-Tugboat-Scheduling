from src.problems.mtrsp.components import *
import math

def robust_feasible_scheduling_s9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Feasible Scheduling (RFS) Heuristic.
    
    Fixes feasibility by:
    1. Using provided helper functions (get_tugboat_state) for accurate state tracking.
    2. Implementing a strict 'Can Reach and Return' check for fuel and time.
    3. Ensuring all collaborative tugboats synchronize at the same start_time.
    4. Validating against planning_horizon and time windows simultaneously.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Use helper to get unassigned tasks
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem parameters
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Get current state for all tugboats using helper functions
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        # Calculate current fuel spent to check remaining capacity
        fuel_spent = problem_state['get_tugboat_fuel_used'](k)
        state['fuel_spent'] = fuel_spent
        tug_states.append(state)

    candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        viable_tugs = []
        for k in range(num_tugboats):
            state = tug_states[k]
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # 1. Time Feasibility: Can reach task entrance?
            travel_time = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival_time = curr_time + travel_time
            
            # Must arrive before time window upper bound
            if arrival_time > task_tw_upper[t_idx]:
                continue
                
            # Earliest possible start for THIS tugboat
            earliest_start_k = max(arrival_time, task_tw_lower[t_idx])
            
            # 2. Planning Horizon Check: Can finish service?
            if earliest_start_k + task_service_time[t_idx] > planning_horizon:
                continue
            
            # 3. Fuel Feasibility: Can reach, serve, AND return to depot?
            service_fuel = (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            transit_fuel = (tugboat_beta[k] * tugboat_hp[k] * travel_time)
            # Return to depot from task exit (node num_tasks + 1)
            return_travel = time_matrix.get(f"{tid}_{num_tasks + 1}", 0.0)
            return_fuel = (tugboat_beta[k] * tugboat_hp[k] * return_travel)
            
            if state['fuel_spent'] + transit_fuel + service_fuel + return_fuel > tugboat_fuel_cap[k]:
                continue
                
            # Potential score for this tugboat (prefer low fuel use and early arrival)
            tug_score = -(earliest_start_k * 0.7 + (transit_fuel / tugboat_fuel_cap[k]) * 0.3)
            viable_tugs.append({
                'id': k,
                'earliest_start': earliest_start_k,
                'score': tug_score,
                'hp': tugboat_hp[k]
            })
            
        if not viable_tugs:
            continue
            
        # Sort tugboats by score to pick the most efficient ones
        viable_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        # Try to satisfy HP requirement
        selected_tugs = []
        current_hp = 0.0
        final_start_time = 0.0
        
        for vt in viable_tugs:
            selected_tugs.append(vt['id'])
            current_hp += vt['hp']
            final_start_time = max(final_start_time, vt['earliest_start'])
            
            if current_hp >= req_hp:
                break
        
        # Validate if the group is feasible
        if current_hp >= req_hp and len(selected_tugs) <= max_tugs_allowed:
            # Re-check planning horizon for the synchronized start time
            if final_start_time + task_service_time[t_idx] <= planning_horizon:
                # Heuristic Priority: Urgency (window end) + HP Efficiency
                urgency = 1.0 / (task_tw_upper[t_idx] - final_start_time + 0.1)
                hp_efficiency = req_hp / current_hp
                priority = urgency * 10.0 + hp_efficiency * 5.0
                
                candidates.append({
                    'tid': tid,
                    'tugs': selected_tugs,
                    'start': final_start_time,
                    'priority': priority
                })

    if not candidates:
        return None, algorithm_data

    # Select the task with the highest priority
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = candidates[0]
    
    # Since we use current_time from tug_states, these tasks are always appended to the end of existing routes
    op = AppendTaskOperator(
        tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
        task_id=best['tid'],
        start_time=best['start']
    )

    return op, algorithm_data
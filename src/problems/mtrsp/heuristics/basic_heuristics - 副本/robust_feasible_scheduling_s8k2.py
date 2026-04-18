from src.problems.mtrsp.components import *
import math

def robust_feasible_scheduling_s8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Feasible Scheduling (RFS).
    
    Fixes:
    1. Strict Fuel Check: Includes return-to-depot fuel in every feasibility check.
    2. Strict Time Check: Ensures arrival >= finish_prev + travel AND arrival >= window_start.
    3. Horizon Check: Ensures completion + return_to_depot <= planning_horizon.
    4. Index Safety: Uses 0-indexed lists and 1-indexed task IDs correctly.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # Get unassigned tasks
    assigned_tasks = set(current_solution.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data
    
    # Extract problem data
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
    
    # 1. Pre-calculate Tugboat States (Current end of route)
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats # 0 is start depot
    tug_fuel_spent = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0
        fuel = 0.0
        
        for tid in route:
            t_idx = tid - 1
            # Travel to task entrance
            travel_time = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival_time = max(curr_time + travel_time, task_tw_lower[t_idx])
            
            # Fuel: Travel + Service
            fuel += tugboat_beta[k] * tugboat_hp[k] * travel_time
            fuel += tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            
            curr_time = arrival_time + task_service_time[t_idx]
            curr_loc = tid # Position is now task exit
            
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc
        tug_fuel_spent[k] = fuel

    # 2. Evaluate Candidates with Strict Feasibility
    task_candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find all tugboats that can reach this task within time and fuel
        viable_tugs = []
        for k in range(num_tugboats):
            # A. Time Feasibility
            travel_to = time_matrix.get(f"{tug_locs[k]}_{tid}", 0.0)
            arrival = max(tug_times[k] + travel_to, task_tw_lower[t_idx])
            finish = arrival + task_service_time[t_idx]
            
            if arrival > task_tw_upper[t_idx]:
                continue
            
            # B. Planning Horizon Feasibility (must be able to return to depot)
            travel_back = time_matrix.get(f"{tid}_{num_tasks + 1}", 0.0)
            if finish + travel_back > planning_horizon:
                continue
                
            # C. Fuel Feasibility (Current + TravelTo + Service + MandatoryReturn)
            f_to = tugboat_beta[k] * tugboat_hp[k] * travel_to
            f_service = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            f_back = tugboat_beta[k] * tugboat_hp[k] * travel_back
            
            if tug_fuel_spent[k] + f_to + f_service + f_back > tugboat_fuel_cap[k]:
                continue
                
            viable_tugs.append({
                'k': k, 
                'arrival': arrival, 
                'hp': tugboat_hp[k],
                'added_fuel': f_to + f_service # f_back is reserved for later
            })
            
        if not viable_tugs:
            continue
            
        # Try to satisfy HP requirement
        # Sort by arrival time primarily, then by horsepower efficiency
        viable_tugs.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for v in viable_tugs:
            selected_tugs.append(v['k'])
            current_hp += v['hp']
            max_arrival = max(max_arrival, v['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_t:
                    # Found a valid assignment
                    # Priority Score: Minimize start time and maximize HP efficiency
                    slack = task_tw_upper[t_idx] - max_arrival
                    efficiency = req_hp / current_hp
                    # Weight slack (urgency) and efficiency (resource preservation)
                    priority = (1.0 / (max_arrival + 1.0)) * 100 + efficiency * 10
                    
                    task_candidates.append({
                        'task_id': tid,
                        'tugboat_ids': selected_tugs,
                        'start_time': max_arrival,
                        'priority': priority
                    })
                break

    if not task_candidates:
        return None, algorithm_data

    # 3. Select Best Candidate
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = task_candidates[0]
    
    # 4. Return Append Operator (Safe for construction)
    # Append is always feasible if the start_time >= tug_times[k]
    return AppendTaskOperator(
        tugboat_ids=best['tugboat_ids'] if len(best['tugboat_ids']) > 1 else best['tugboat_ids'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    ), algorithm_data
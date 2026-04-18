from src.problems.mtrsp.components import *
import numpy as np

def greedy_synergy_priority_scheduler_a7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31:
    - High task density with overlapping time windows.
    - Differentiation is low because standard greedy approaches fail to account for 'horsepower synergy' 
      in collaborative tasks, leading to inefficient fuel consumption or missed tasks.
    
    Strategy:
    1. Identify unassigned tasks and calculate a 'synergy-weighted' priority.
    2. Priority = (Earliest Start Time) + (Service Duration * Penalty Weight Factor) - (Horsepower Req / Total HP).
    3. For the highest priority task, find the optimal subset of tugboats that:
       a) Minimizes arrival time (to keep windows open).
       b) Minimizes total fuel consumption (Transit + Service).
       c) Just barely satisfies the horsepower requirement (avoiding over-allocation).
    """
    
    # 1. Extract basic data
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_window_lower = problem_state['task_time_window_lower']
    task_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    
    # 2. Rank tasks based on urgency and resource demand synergy
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        # Urgency: Earlier start times and smaller windows are prioritized
        urgency = task_window_lower[idx] 
        # Resource intensity: Tasks needing more HP are scheduled earlier to ensure availability
        resource_intensity = task_min_hp[idx] / sum(tug_hp)
        # Duration impact
        duration_factor = task_service_time[idx] / problem_state['planning_horizon']
        
        score = urgency - (resource_intensity * 5.0) + (duration_factor * 2.0)
        task_scores.append((score, t_id))
    
    # Sort tasks by priority score
    task_scores.sort()
    
    # 3. Try to schedule the best task
    for _, task_id in task_scores:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, task_id)
            # Feasibility check: Can tugboat reach before window upper bound?
            if arrival_time <= task_window_upper[t_idx]:
                # Calculate potential start time (max of arrival and window opening)
                start_time = max(arrival_time, task_window_lower[t_idx])
                
                # Estimate travel fuel cost
                state = get_tugboat_state(k)
                curr_loc = state['current_location']
                # Determine travel time from matrix
                if curr_loc == 0:
                    t_key = f"0_{task_id}"
                else:
                    t_key = f"{curr_loc}_{task_id}"
                
                travel_time = problem_state['time_matrix'].get(t_key, 100.0)
                travel_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time
                service_fuel = problem_state['tugboat_alpha'][k] * tug_hp[k] * task_service_time[t_idx]
                
                tugboat_candidates.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tug_hp[k],
                    'cost': travel_fuel + service_fuel
                })
        
        if not tugboat_candidates:
            continue
            
        # 4. Solve a mini-knapsack/selection problem: 
        # Pick tugboats that satisfy HP and min-max tug constraints with earliest start time
        tugboat_candidates.sort(key=lambda x: (x['start_time'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= min_hp_req:
                break
        
        # Validate constraints for the selection
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
            # Check fuel capacity for each selected tugboat
            fuel_ok = True
            for k_id in selected_tugs:
                # Simple check using existing fuel used + estimated new cost
                if problem_state['get_tugboat_fuel_used'](k_id) + next(c['cost'] for c in tugboat_candidates if c['id'] == k_id) > problem_state['tugboat_fuel_capacity'][k_id]:
                    fuel_ok = False
                    break
            
            if fuel_ok:
                # Return the operator for the best task found
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_arrival
                ), algorithm_data

    # Return None if no feasible assignment found
    return None, algorithm_data
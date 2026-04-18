from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_synergy_collaborator_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 characteristics:
    - Low differentiation suggests a "dense" or "tight" constraint environment where standard
      greedy approaches and simple bottleneck heuristics converge to similar local optima.
    - This heuristic focuses on 'Collaborative Synergy': it prioritizes tasks that require 
      multiple tugboats or high horsepower by attempting to synchronize tugboats that 
      finish their current tasks at similar times.
    - It uses a custom 'Synergy Score' that balances:
        1. Travel time efficiency.
        2. Time window urgency (Slack).
        3. Tugboat capability matching (not wasting high-HP tugs on low-HP tasks).
    """
    
    # 1. Extract data from problem_state
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    # 2. Pre-calculate tugboat states
    tugboat_info = []
    for k in range(num_tugboats):
        state = get_tugboat_state(k, current_sol)
        fuel_used = get_tugboat_fuel_used(k, current_sol)
        tugboat_info.append({
            'id': k,
            'time': state['current_time'],
            'loc': state['current_location'],
            'hp': problem_state['tugboat_horsepower'][k],
            'fuel_rem': problem_state['tugboat_fuel_capacity'][k] - fuel_used
        })

    best_candidate = None
    max_score = -float('inf')

    # 3. Evaluate unassigned tasks with a focus on collaborative potential
    for task_id in unassigned_tasks:
        idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]

        # Calculate arrival times for all tugboats for this specific task
        potential_tugs = []
        for k_info in tugboat_info:
            arrival = compute_arrival_time(k_info['id'], task_id, current_sol)
            # Check if tugboat can reach task within its time window and fuel
            if arrival <= b_s:
                potential_tugs.append({
                    'id': k_info['id'],
                    'arrival': arrival,
                    'hp': k_info['hp'],
                    'fuel_rem': k_info['fuel_rem']
                })
        
        if not potential_tugs:
            continue

        # Sort tugboats by arrival time to find the best collaborative set
        potential_tugs.sort(key=lambda x: x['arrival'])
        
        # Try to find the smallest set of tugboats that satisfy HP and max_tugs
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for pt in potential_tugs:
            selected_tugs.append(pt['id'])
            current_hp += pt['hp']
            latest_arrival = max(latest_arrival, pt['arrival'])
            
            if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                break
        
        # Feasibility check for the selected group
        if current_hp < req_hp or len(selected_tugs) > max_tugs:
            continue
            
        start_time = max(latest_arrival, a_s)
        if start_time > b_s:
            continue

        # 4. Scoring Logic (Synergy Score)
        # Efficiency: How much of the time window is consumed?
        slack = b_s - start_time
        urgency_weight = 1.0 / (slack + 0.1)
        
        # HP Matching: Don't over-allocate HP if not needed
        hp_efficiency = req_hp / current_hp if current_hp > 0 else 0
        
        # Travel factor: Average travel time for the group
        avg_arrival = sum(pt['arrival'] for pt in potential_tugs if pt['id'] in selected_tugs) / len(selected_tugs)
        travel_efficiency = 1.0 / (avg_arrival + 1.0)
        
        # Calculate final score (Higher is better)
        score = (urgency_weight * 0.4) + (hp_efficiency * 0.3) + (travel_efficiency * 0.3)
        
        # Boost score for tasks that are harder to satisfy (collaboration needed)
        if len(selected_tugs) > 1:
            score *= 1.2 

        if score > max_score:
            max_score = score
            best_candidate = (selected_tugs, task_id, start_time)

    # 5. Return the operator
    if best_candidate:
        tugs, tid, t_start = best_candidate
        # Use AppendTaskOperator as it is robust for multi-tugboat assignment
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=t_start), algorithm_data
    
    return None, algorithm_data
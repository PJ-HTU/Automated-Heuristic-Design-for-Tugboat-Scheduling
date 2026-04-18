from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_efficiency_q9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 characteristics: Low differentiation suggests a high density of tasks or 
    tight constraints where standard greedy approaches often pick 'good enough' but not 
    globally efficient collaborative assignments.
    
    Strategy: 
    1. Focus on 'Collaborative Efficiency': Prioritize unassigned tasks based on a 
       composite score of (Time Window Urgency / Minimum Horsepower Requirement).
    2. Search for the tugboat combination that minimizes the 'Delta Fuel' while 
       meeting the horsepower requirement, rather than just picking the first available.
    3. Handles multi-tugboat tasks by evaluating the earliest possible synchronized 
       arrival of multiple tugboats.
    """
    
    # 1. Extract state and helper functions
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    # 2. Score unassigned tasks
    # For Instance 31, we prioritize tasks that are about to expire but have high HP needs
    # as these are the hardest to fit later in the schedule.
    task_scores = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        window_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        urgency = problem_state['task_time_window_upper'][idx]
        hp_req = problem_state['task_min_horsepower'][idx]
        # Composite score: lower is higher priority
        score = urgency * (window_width / (hp_req + 1.0))
        task_scores.append((score, t_id))
    
    task_scores.sort() # Process tasks with smallest scores first

    # 3. Try to find a feasible assignment for the best tasks
    for _, task_id in task_scores:
        idx = task_id - 1
        hp_min = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        t_start_window = problem_state['task_time_window_lower'][idx]
        t_end_window = problem_state['task_time_window_upper'][idx]
        service_duration = problem_state['task_service_time'][idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival = compute_arrival_time(k, task_id, current_sol)
            # A tugboat can start at max(arrival, window_lower)
            earliest_k_start = max(arrival, t_start_window)
            
            if earliest_k_start <= t_end_window:
                # Calculate marginal fuel (travel to task + service)
                state = get_tugboat_state(k, current_sol)
                loc_i = state['current_location']
                
                # Transit fuel: beta * HP * time
                transit_time = problem_state['time_matrix'].get(f"{loc_i}_{task_id}", 1000.0)
                transit_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * transit_time
                # Service fuel: alpha * HP * duration
                service_fuel = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * service_duration
                
                # Check fuel capacity
                current_fuel = get_tugboat_fuel_used(k, current_sol)
                # Estimate return fuel (conservative)
                return_time = problem_state['time_matrix'].get(f"{task_id}_{num_tasks+1}", 1.0)
                return_fuel = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * return_time
                
                if current_fuel + transit_fuel + service_fuel + return_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                    tugboat_candidates.append({
                        'id': k,
                        'earliest_start': earliest_k_start,
                        'hp': problem_state['tugboat_horsepower'][k],
                        'fuel_cost': transit_fuel + service_fuel
                    })
        
        if not tugboat_candidates:
            continue
            
        # Try to find a subset of tugboats that satisfies HP and Max Tugs
        # Sort candidates by earliest_start, then by fuel efficiency
        tugboat_candidates.sort(key=lambda x: (x['earliest_start'], x['fuel_cost'] / (x['hp'] + 1)))
        
        # Simple sliding window/greedy selection for collaboration
        # We need a group where ALL can start at the same time (synchronized)
        selected_tugs = []
        current_hp = 0.0
        latest_start_in_group = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start_in_group = max(latest_start_in_group, cand['earliest_start'])
            
            if current_hp >= hp_min and len(selected_tugs) <= max_tugs:
                # Check if the synchronized start is still within window
                if latest_start_in_group <= t_end_window:
                    # Success! Create operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_start_in_group
                    ), algorithm_data
                else:
                    # Too late, reset and try next combination
                    selected_tugs = []
                    current_hp = 0.0
                    latest_start_in_group = 0.0
            elif len(selected_tugs) > max_tugs:
                # Exceeded max tugs, remove the one that contributed least HP per cost
                # But for this specialized version, we just break and try a different task
                break

    # If no task can be appended
    return None, algorithm_data
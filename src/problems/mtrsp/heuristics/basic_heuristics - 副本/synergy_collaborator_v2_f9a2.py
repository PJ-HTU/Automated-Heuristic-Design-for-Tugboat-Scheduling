from src.problems.mtrsp.components import *
import numpy as np

def synergy_collaborator_v2_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Fixed Greedy Synergy Heuristic.
    Prioritizes tasks requiring collaboration while strictly enforcing fuel, 
    planning horizon, and return-to-depot constraints.
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    # 1. Pre-calculate current tugboat states and fuel usage
    tugboat_info = []
    for k in range(num_tugboats):
        state = get_tugboat_state(k, current_sol)
        fuel_consumed = get_tugboat_fuel_used(k, current_sol)
        tugboat_info.append({
            'id': k,
            'time': state['current_time'],
            'loc': state['current_location'],
            'hp': problem_state['tugboat_horsepower'][k],
            'fuel_cap': problem_state['tugboat_fuel_capacity'][k],
            'fuel_rem': problem_state['tugboat_fuel_capacity'][k] - fuel_consumed,
            'alpha': problem_state['tugboat_alpha'][k],
            'beta': problem_state['tugboat_beta'][k]
        })

    best_candidate = None
    max_score = -float('inf')

    # 2. Evaluate tasks
    for task_id in unassigned_tasks:
        idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]

        # Filter tugboats that can reach the task before the deadline
        potential_tugs = []
        for k_info in tugboat_info:
            arrival = compute_arrival_time(k_info['id'], task_id, current_sol)
            if arrival <= b_s:
                potential_tugs.append({
                    'info': k_info,
                    'arrival': arrival
                })
        
        if not potential_tugs:
            continue

        # Sort by arrival time to minimize waiting/delay
        potential_tugs.sort(key=lambda x: x['arrival'])
        
        # 3. Form a candidate group for collaboration
        selected_tugs = []
        grp_hp = 0.0
        latest_arrival = 0.0
        
        for pt in potential_tugs:
            selected_tugs.append(pt)
            grp_hp += pt['info']['hp']
            latest_arrival = max(latest_arrival, pt['arrival'])
            if grp_hp >= req_hp:
                break
        
        # Check basic task requirements
        if grp_hp < req_hp or len(selected_tugs) > max_tugs:
            continue
            
        # Proposed start time
        t_start = max(latest_arrival, a_s)
        t_end = t_start + duration
        
        # 4. Strict Feasibility Check (Fuel + Time + Return)
        group_ids = []
        is_feasible = True
        
        for pt in selected_tugs:
            k = pt['info']
            # Calculate additional fuel for this specific task
            # (1) Travel to task: beta * HP * travel_time
            travel_to_time = pt['arrival'] - k['time']
            fuel_to = k['beta'] * k['hp'] * travel_to_time
            
            # (2) Service: alpha * HP * duration
            fuel_service = k['alpha'] * k['hp'] * duration
            
            # (3) Return to depot: beta * HP * travel_back
            # Note: task exit to depot (node num_tasks + 1)
            back_key = f"{task_id}_{num_tasks + 1}"
            t_back = time_matrix.get(back_key, 0.0)
            fuel_back = k['beta'] * k['hp'] * t_back
            
            total_needed = fuel_to + fuel_service + fuel_back
            
            # Check fuel capacity and planning horizon
            if total_needed > k['fuel_rem'] or (t_end + t_back) > horizon:
                is_feasible = False
                break
            group_ids.append(k['id'])
            
        if not is_feasible:
            continue

        # 5. Scoring Logic
        slack = b_s - t_start
        urgency = 1.0 / (slack + 0.5)
        hp_efficiency = req_hp / grp_hp
        
        # Score favors high-HP efficiency and urgency
        score = (urgency * 0.5) + (hp_efficiency * 0.5)
        if len(group_ids) > 1:
            score *= 1.1 # Synergy bonus

        if score > max_score:
            max_score = score
            best_candidate = (group_ids, task_id, t_start)

    if best_candidate:
        tugs, tid, t_val = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=t_val), algorithm_data
    
    return None, algorithm_data
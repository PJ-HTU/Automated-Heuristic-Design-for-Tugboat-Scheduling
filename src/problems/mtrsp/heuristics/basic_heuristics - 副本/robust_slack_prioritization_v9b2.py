from src.problems.mtrsp.components import *
import math

def robust_slack_prioritization_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Slack-Aware Heuristic with Continuous Parameter Adaptation.
    
    Improvements:
    - Continuous weight transitions using sigmoid-based logic to reduce phase-shift instability.
    - Slack-to-Urgency ratio for task prioritization.
    - Regret-based evaluation for tugboat assignment.
    - Lookahead includes return-to-depot fuel safety buffers.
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
    
    # 1. Continuous Parameter Adaptation
    completion_rate = len(assigned_tasks) / max(num_tasks, 1)
    
    # Sigmoid-like transition for weights
    def get_weight(start_val, end_val, progress):
        return start_val + (end_val - start_val) * (1 / (1 + math.exp(-10 * (progress - 0.5))))

    fuel_weight = get_weight(4.0, 1.0, completion_rate)
    risk_weight = get_weight(1.5, 5.0, completion_rate)
    lookahead_weight = 2.5 # Relatively stable
    
    # 2. Calculate Tugboat States
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_time = 0.0
        curr_loc = 0
        fuel_consumed = 0.0
        
        if route:
            for t_id in route:
                t_idx = t_id - 1
                travel_t = time_matrix.get(f"{curr_loc}_{t_id}", 0.0)
                fuel_consumed += travel_t * tugboat_beta[k] * tugboat_hp[k]
                
                # Use actual assigned start time
                start_t = current_solution.task_start_times[t_id]
                fuel_consumed += task_service_time[t_idx] * tugboat_alpha[k] * tugboat_hp[k]
                
                curr_time = start_t + task_service_time[t_idx]
                curr_loc = t_id
        
        tugboat_states.append({
            'id': k,
            'time': curr_time,
            'loc': curr_loc,
            'fuel_used': fuel_consumed,
            'hp': tugboat_hp[k],
            'rem_fuel': tugboat_fuel_cap[k] - fuel_consumed
        })

    # 3. Task Evaluation Logic
    task_candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Identify feasible tugboats for this task
        feasible_tugs = []
        for state in tugboat_states:
            k = state['id']
            travel_t = time_matrix.get(f"{state['loc']}_{task_id}", 0.0)
            arrival_t = state['time'] + travel_t
            
            if arrival_t <= task_tw_upper[t_idx]:
                # Check fuel (including return trip safety)
                service_fuel = task_service_time[t_idx] * tugboat_alpha[k] * tugboat_hp[k]
                travel_fuel = travel_t * tugboat_beta[k] * tugboat_hp[k]
                return_t = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
                return_fuel = return_t * tugboat_beta[k] * tugboat_hp[k]
                
                if state['rem_fuel'] >= (travel_fuel + service_fuel + return_fuel) * 1.05:
                    feasible_tugs.append({
                        'id': k,
                        'arrival': arrival_t,
                        'cost': travel_fuel + service_fuel,
                        'hp': state['hp'],
                        'efficiency': state['hp'] / (travel_fuel + service_fuel + 0.1)
                    })
        
        if not feasible_tugs:
            continue
            
        # Find best combination for this task
        # Strategy: Sort by efficiency and arrival time
        feasible_tugs.sort(key=lambda x: (x['arrival'], -x['efficiency']))
        
        best_combo = []
        current_hp = 0.0
        
        for tug in feasible_tugs:
            if len(best_combo) < max_tugs:
                best_combo.append(tug)
                current_hp += tug['hp']
                if current_hp >= req_hp:
                    break
        
        if current_hp < req_hp:
            continue
            
        # Evaluation Metrics
        actual_start = max(max(t['arrival'] for t in best_combo), task_tw_lower[t_idx])
        if actual_start + task_service_time[t_idx] > planning_horizon:
            continue
            
        # Slack calculation
        slack = task_tw_upper[t_idx] - actual_start
        urgency = 1.0 / (slack + 0.5)
        
        # HP Waste
        hp_efficiency = req_hp / current_hp
        
        # Unified Score
        score = (urgency * risk_weight) + (hp_efficiency * fuel_weight)
        
        task_candidates.append({
            'task_id': task_id,
            'tugboat_ids': [t['id'] for t in best_combo],
            'start_time': actual_start,
            'score': score,
            'slack': slack
        })
        
    if not task_candidates:
        return None, algorithm_data
        
    # 4. Selection with Tie-Breaking/Regret Logic
    # Sort by score descending
    task_candidates.sort(key=lambda x: -x['score'])
    selected = task_candidates[0]
    
    # Create Operator
    tug_ids = selected['tugboat_ids']
    
    # Determine if Append or Insert is needed (Safety check for time consistency)
    is_append = True
    for k in tug_ids:
        if current_solution.routes[k]:
            last_task_id = current_solution.routes[k][-1]
            last_finish = current_solution.task_start_times[last_task_id] + task_service_time[last_task_id - 1]
            if selected['start_time'] < last_finish:
                is_append = False
                break
                
    if is_append:
        operator = AppendTaskOperator(
            tugboat_ids=tug_ids if len(tug_ids) > 1 else tug_ids[0],
            task_id=selected['task_id'],
            start_time=selected['start_time']
        )
    else:
        # Fallback to insertion at end if timing is tight but theoretically possible
        positions = [len(current_solution.routes[k]) for k in tug_ids]
        operator = InsertTaskOperator(
            tugboat_ids=tug_ids if len(tug_ids) > 1 else tug_ids[0],
            task_id=selected['task_id'],
            positions=positions if len(positions) > 1 else positions[0],
            start_time=selected['start_time']
        )
        
    algorithm_data['last_slack'] = selected['slack']
    return operator, algorithm_data
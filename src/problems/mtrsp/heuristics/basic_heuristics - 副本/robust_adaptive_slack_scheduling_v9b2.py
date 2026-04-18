from src.problems.mtrsp.components import *
import math
import random

def robust_adaptive_slack_scheduling_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Slack-based Scheduling (RASS).
    
    Improvements:
    - Replaces absolute risk with dimensionless Slack-to-Duration ratios.
    - Uses Softmax-weighted selection to reduce greedy bias and improve stability.
    - Normalizes all scoring components (fuel, time, proximity) to [0, 1] range.
    - Implements a dynamic fuel buffer that adapts to the remaining task count.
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
    
    # Initialize/Update algorithm data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate global statistics for normalization
    completion_rate = len(assigned_tasks) / num_tasks
    avg_service = sum(task_service_time) / num_tasks
    
    # Calculate tugboat states
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locations = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for t_id in route:
            t_idx = t_id - 1
            travel = time_matrix.get(f'{curr_loc}_{t_id}', 0.0)
            arr = max(curr_time + travel, current_solution.task_start_times[t_id])
            
            # Fuel calc
            tugboat_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * travel + 
                                   tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            curr_time = arr + task_service_time[t_idx]
            curr_loc = t_id
        tugboat_end_times[k] = curr_time
        tugboat_end_locations[k] = curr_loc

    # Dynamic weights based on completion phase
    if completion_rate < 0.4:
        w_fuel, w_slack, w_proximity = 0.5, 0.2, 0.3
    elif completion_rate < 0.8:
        w_fuel, w_slack, w_proximity = 0.3, 0.4, 0.3
    else:
        w_fuel, w_slack, w_proximity = 0.1, 0.7, 0.2

    candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_allowed = task_max_tugs[t_idx]
        
        # Identify feasible tugboats for this task
        viable = []
        for k in range(num_tugboats):
            travel_time = time_matrix.get(f'{tugboat_end_locations[k]}_{task_id}', 0.0)
            arrival = tugboat_end_times[k] + travel_time
            
            if arrival <= task_tw_upper[t_idx]:
                # Fuel check with dynamic safety margin (more tasks = more margin)
                return_travel = time_matrix.get(f'{task_id}_{num_tasks+1}', 0.0)
                fuel_req = (tugboat_beta[k] * tugboat_hp[k] * (travel_time + return_travel) + 
                           tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
                
                safety_margin = 0.98 - (0.1 * (1.0 - completion_rate)) # 0.88 to 0.98
                if tugboat_fuel_used[k] + fuel_req <= tugboat_fuel_cap[k] * safety_margin:
                    viable.append({
                        'id': k,
                        'hp': tugboat_hp[k],
                        'arrival': arrival,
                        'travel': travel_time,
                        'fuel_score': fuel_req / (tugboat_fuel_cap[k] + 1)
                    })
        
        if not viable:
            continue
            
        # Find best combination for this task
        # Strategy: Minimize excess HP and maximize earliest start
        viable.sort(key=lambda x: x['hp'], reverse=True)
        
        best_combo = None
        # Try single tugboat
        for v in sorted(viable, key=lambda x: x['hp']):
            if v['hp'] >= req_hp:
                start_t = max(v['arrival'], task_tw_lower[t_idx])
                if start_t + task_service_time[t_idx] <= planning_horizon:
                    best_combo = ([v['id']], start_t, v['fuel_score'], v['travel'])
                    break
        
        # Try multi-tugboat if single fails or if we are in late phase (aggressive)
        if not best_combo and max_allowed > 1:
            viable.sort(key=lambda x: x['arrival']) # Focus on time for multi-tug
            subset = []
            current_hp = 0
            for v in viable:
                subset.append(v)
                current_hp += v['hp']
                if current_hp >= req_hp:
                    break
            
            if current_hp >= req_hp and len(subset) <= max_allowed:
                start_t = max(max(v['arrival'] for v in subset), task_tw_lower[t_idx])
                if start_t + task_service_time[t_idx] <= planning_horizon:
                    avg_fuel = sum(v['fuel_score'] for v in subset) / len(subset)
                    max_travel = max(v['travel'] for v in subset)
                    best_combo = ([v['id'] for v in subset], start_t, avg_fuel, max_travel)

        if best_combo:
            tugs, start_t, fuel_s, travel_t = best_combo
            # Slack: dimensionless urgency
            slack = (task_tw_upper[t_idx] - start_t) / (task_service_time[t_idx] + 0.1)
            slack_score = 1.0 / (slack + 1.0) # Higher is more urgent
            
            # Proximity: normalized by max travel in matrix if possible, else heuristic
            prox_score = 1.0 / (travel_t / avg_service + 1.0)
            
            # Total score
            total_score = (w_slack * slack_score + 
                           w_fuel * (1.0 - fuel_s) + 
                           w_proximity * prox_score)
            
            candidates.append({
                'task_id': task_id,
                'tugs': tugs,
                'start_time': start_t,
                'score': total_score
            })

    if not candidates:
        return None, algorithm_data

    # Robust Selection: Softmax-based or restricted tournament to avoid greedy noise
    candidates.sort(key=lambda x: x['score'], reverse=True)
    
    # Use top-3 or top-10% restricted choice to ensure stability
    pool_size = max(1, min(len(candidates), 3))
    top_candidates = candidates[:pool_size]
    
    # Softmax-like selection probability
    scores = [c['score'] for c in top_candidates]
    if len(scores) > 1:
        exp_scores = [math.exp(s * 5.0) for s in scores] # Sensitivity factor 5.0
        sum_exp = sum(exp_scores)
        probs = [es / sum_exp for es in exp_scores]
        selected = random.choices(top_candidates, weights=probs, k=1)[0]
    else:
        selected = top_candidates[0]

    # Create Operator
    t_ids = selected['tugs']
    is_append = True
    for k in t_ids:
        if current_solution.routes[k] and selected['start_time'] < tugboat_end_times[k]:
            is_append = False
            break
            
    if is_append:
        op = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=selected['task_id'],
            start_time=selected['start_time']
        )
    else:
        # Fallback to insertion at the end (safe behavior)
        pos = [len(current_solution.routes[k]) for k in t_ids]
        op = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=selected['task_id'],
            positions=pos if len(pos) > 1 else pos[0],
            start_time=selected['start_time']
        )
        
    return op, algorithm_data
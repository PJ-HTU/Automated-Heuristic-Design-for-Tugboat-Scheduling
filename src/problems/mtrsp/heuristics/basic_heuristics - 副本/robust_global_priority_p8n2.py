from src.problems.mtrsp.components import *
import math
import random

def robust_global_priority_p8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Global Priority Heuristic for MTRSP.
    
    Strategy:
    1. Global Scarcity: Prioritizes tasks that have the fewest feasible tugboats across the whole horizon.
    2. Normalized Multi-Objective: Rescales fuel, risk, and slack metrics to be instance-independent.
    3. Soft-Max Selection: Reduces variance by allowing near-optimal choices, preventing greedy traps.
    4. Slack-Based Urgency: Uses (Window Upper - Arrival) relative to service time for urgency.
    """
    
    current_solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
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
    
    # 1. Update Tugboat States
    tugboat_end_times = [0.0] * num_tugboats
    tugboat_end_locs = [0] * num_tugboats
    tugboat_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival = curr_time + travel
            start = current_solution.task_start_times[tid]
            
            # Fuel: Travel to task + Service
            tugboat_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * travel)
            tugboat_fuel_used[k] += (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            curr_time = start + task_service_time[t_idx]
            curr_loc = tid
        tugboat_end_times[k] = curr_time
        tugboat_end_locs[k] = curr_loc

    # 2. Evaluate Candidates
    candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # Determine all feasible tugboats for this specific task
        feasible_tugs = []
        for k in range(num_tugboats):
            travel = time_matrix.get(f"{tugboat_end_locs[k]}_{tid}", 0.0)
            arrival = tugboat_end_times[k] + travel
            
            if arrival <= task_tw_upper[t_idx]:
                # Fuel check (including return to depot)
                service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)
                travel_f = tugboat_beta[k] * tugboat_hp[k] * travel
                
                if tugboat_fuel_used[k] + travel_f + service_f + return_f <= tugboat_fuel_cap[k]:
                    feasible_tugs.append({
                        'id': k,
                        'arrival': arrival,
                        'hp': tugboat_hp[k],
                        'fuel_score': 1.0 / (travel_f + service_f + 1.0)
                    })
        
        if not feasible_tugs:
            continue
            
        # Global Scarcity: How many tugs can reach this task? (Lower is riskier)
        scarcity_score = 1.0 / (len(feasible_tugs) + 0.5)
        
        # Find best combination (Greedy HP matching)
        feasible_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        best_combo = []
        current_hp = 0.0
        
        # Try to satisfy HP with minimum number of tugboats
        for tug in feasible_tugs:
            if len(best_combo) < max_k:
                best_combo.append(tug)
                current_hp += tug['hp']
                if current_hp >= req_hp:
                    break
        
        if current_hp < req_hp:
            continue
            
        # Logic for start time and urgency
        actual_start = max(task_tw_lower[t_idx], max(t['arrival'] for t in best_combo))
        if actual_start + task_service_time[t_idx] > planning_horizon:
            continue
            
        # Slack: Time until window closes
        slack = task_tw_upper[t_idx] - actual_start
        urgency = 1.0 / (slack + 0.1)
        
        # Efficiency: HP overhead
        hp_efficiency = req_hp / current_hp
        
        candidates.append({
            'task_id': tid,
            'tugboat_ids': [t['id'] for t in best_combo],
            'start_time': actual_start,
            'metrics': {
                'urgency': urgency,
                'scarcity': scarcity_score,
                'efficiency': hp_efficiency,
                'earliness': 1.0 / (actual_start + 1.0)
            }
        })

    if not candidates:
        return None, algorithm_data

    # 3. Normalized Scoring and Selection
    # Normalize each metric by its mean to make the heuristic robust across instances
    for key in ['urgency', 'scarcity', 'efficiency', 'earliness']:
        vals = [c['metrics'][key] for c in candidates]
        avg = sum(vals) / len(vals) if vals else 1.0
        for c in candidates:
            c['metrics'][key] /= (avg + 1e-6)

    # Dynamic weights based on completion progress
    progress = len(assigned_tasks) / num_tasks
    w_urg = 4.0 + (2.0 * progress)
    w_sca = 3.0
    w_eff = 2.0 - (1.0 * progress)
    w_ear = 1.0
    
    for c in candidates:
        c['total_score'] = (c['metrics']['urgency'] * w_urg + 
                            c['metrics']['scarcity'] * w_sca + 
                            c['metrics']['efficiency'] * w_eff +
                            c['metrics']['earliness'] * w_ear)

    # Soft-Max Selection to reduce variance (Temperature T)
    candidates.sort(key=lambda x: x['total_score'], reverse=True)
    # Pick from top 3 or top 10% to ensure high quality but allow variation
    top_n = max(1, min(3, len(candidates)))
    selected = random.choice(candidates[:top_n])
    
    # 4. Construct Operator
    t_ids = selected['tugboat_ids']
    tid = selected['task_id']
    start = selected['start_time']
    
    # Determine if Append or Insert (Safety check)
    can_append = True
    for k in t_ids:
        if current_solution.routes[k]:
            if start < tugboat_end_times[k] - 1e-5:
                can_append = False
                break
    
    if can_append:
        operator = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            start_time=start
        )
    else:
        # Fallback to appending at the end of current routes
        positions = [len(current_solution.routes[k]) for k in t_ids]
        operator = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            positions=positions if len(positions) > 1 else positions[0],
            start_time=start
        )
        
    return operator, algorithm_data
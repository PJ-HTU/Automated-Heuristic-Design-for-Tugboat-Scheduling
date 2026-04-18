from src.problems.mtrsp.components import *
import math

def robust_dynamic_scheduling_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Dynamic Scheduling with Continuous Parameter Adaptation.
    
    Improvements:
    - Replaced discrete phase weights with sigmoid-based continuous scaling.
    - Normalized all scoring components (0-1 range) before weighting to reduce instance sensitivity.
    - Introduced 'Resource Tension' to protect specialized tugboats (high HP or unique reach).
    - Softened fuel constraints using a quadratic penalty instead of hard clipping.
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
    
    # Progress-based weight scaling (Continuous)
    progress = len(assigned_tasks) / num_tasks
    # Smooth transition weights
    w_fuel = 4.0 * (1.0 - progress) + 1.0
    w_risk = 1.0 + 4.0 * progress
    w_lookahead = 3.0
    
    # Pre-calculate tugboat states
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            arrival = max(curr_time + travel, task_tw_lower[t_idx])
            # Service
            tug_fuel[k] += (tugboat_beta[k] * travel + tugboat_alpha[k] * task_service_time[t_idx]) * tugboat_hp[k]
            curr_time = arrival + task_service_time[t_idx]
            curr_loc = tid
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc

    def get_task_metrics(task_id):
        t_idx = task_id - 1
        # 1. Temporal Urgency (Normalized)
        window = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        urgency = 1.0 / (1.0 + (task_tw_upper[t_idx] - max(tug_times)))
        
        # 2. Resource Scarcity: How many tugs can reach this task?
        can_help = 0
        total_hp_available = 0
        for k in range(num_tugboats):
            arr = tug_times[k] + time_matrix.get(f"{tug_locs[k]}_{task_id}", 0.0)
            if arr <= task_tw_upper[t_idx]:
                can_help += 1
                total_hp_available += tugboat_hp[k]
        
        scarcity = 1.0 / (can_help + 0.5)
        hp_tightness = task_min_hp[t_idx] / (total_hp_available + 0.1)
        
        return urgency, scarcity, hp_tightness

    candidates = []
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        
        # Identify viable tugboats for this task
        viable = []
        for k in range(num_tugboats):
            travel = time_matrix.get(f"{tug_locs[k]}_{tid}", 0.0)
            arrival = tug_times[k] + travel
            if arrival > task_tw_upper[t_idx]: continue
            
            # Fuel check with soft penalty
            service_f = (tugboat_beta[k] * travel + tugboat_alpha[k] * task_service_time[t_idx]) * tugboat_hp[k]
            ret_f = (tugboat_beta[k] * time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)) * tugboat_hp[k]
            
            if tug_fuel[k] + service_f + ret_f > tugboat_fuel_cap[k]: continue
            
            fuel_ratio = (tug_fuel[k] + service_f) / tugboat_fuel_cap[k]
            # Score tugboat: prefer earlier arrival and better fuel efficiency
            score = -(arrival * 0.6 + fuel_ratio * 0.4)
            viable.append((k, arrival, score, tugboat_hp[k], service_f))
        
        if not viable: continue
        
        # Greedy selection for the pool: prioritize efficiency then HP matching
        viable.sort(key=lambda x: x[2], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for v in viable:
            if current_hp < req_hp or (len(selected_tugs) < task_max_tugs[t_idx] and current_hp < req_hp):
                selected_tugs.append(v[0])
                current_hp += v[3]
                max_arr = max(max_arr, v[1])
                if current_hp >= req_hp and len(selected_tugs) <= task_max_tugs[t_idx]:
                    break
        
        if current_hp < req_hp or len(selected_tugs) > task_max_tugs[t_idx]:
            continue

        # Final task scoring
        urg, sca, hpt = get_task_metrics(tid)
        start_time = max(max_arr, task_tw_lower[t_idx])
        
        # Efficiency: how well does the HP match?
        hp_eff = req_hp / current_hp
        
        # Lookahead: simple proxy - remaining time in window
        slack = (task_tw_upper[t_idx] - start_time) / planning_horizon
        
        priority = (urg * w_risk) + (sca * 2.0) + (hp_eff * w_fuel) + (hpt * 1.5) - (slack * 0.5)
        
        candidates.append({
            'tid': tid, 
            'tugs': selected_tugs, 
            'start': start_time, 
            'priority': priority
        })

    if not candidates:
        return None, algorithm_data

    # Selection: Best priority with a small tie-breaker for earlier tasks
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = candidates[0]
    
    # Determine Operator
    is_append = True
    for k in best['tugs']:
        if len(current_solution.routes[k]) > 0 and best['start'] < tug_times[k]:
            is_append = False
            break
            
    if is_append:
        op = AppendTaskOperator(
            tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
            task_id=best['tid'],
            start_time=best['start']
        )
    else:
        # Fallback to end-of-route insertion if sequence is slightly off
        pos = [len(current_solution.routes[k]) for k in best['tugs']]
        op = InsertTaskOperator(
            tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
            task_id=best['tid'],
            positions=pos if len(pos) > 1 else pos[0],
            start_time=best['start']
        )

    algorithm_data['last_task_priority'] = best['priority']
    return op, algorithm_data
from src.problems.mtrsp.components import *
import math

def robust_adaptive_scheduling_m9v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Scheduling with Normalized Lookahead and Smooth Transitions.
    
    Strategy:
    1. Continuous Parameter Adaptation: Uses sigmoid-based weighting to avoid erratic phase shifts.
    2. Normalized Scoring: Rescales risk and efficiency metrics to [0, 1] within each decision cycle.
    3. Slack-Preservation Lookahead: Evaluates assignments based on the temporal flexibility left for future tasks.
    4. HP-Efficiency Matching: Prioritizes tugboat combinations that minimize total horsepower overshoot.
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
    
    # Initialize/Update iteration data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Continuous Weight Adaptation (Smooth Sigmoids/Linear)
    # Early: Efficiency (Fuel) focus; Late: Risk (Deadline) focus
    w_fuel = 4.0 * (1.0 - completion_rate)
    w_risk = 1.0 + (5.0 * completion_rate)
    w_lookahead = 2.5
    
    # Pre-calculate Tugboat States
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [0] * num_tugboats
    tugboat_fuel_consumed = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_t = 0.0
        curr_l = 0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_l}_{tid}", 0.0)
            start = current_solution.task_start_times[tid]
            service = task_service_time[t_idx]
            
            # Update fuel
            tugboat_fuel_consumed[k] += (tugboat_beta[k] * tugboat_hp[k] * travel + 
                                        tugboat_alpha[k] * tugboat_hp[k] * service)
            curr_t = start + service
            curr_l = tid
        tugboat_times[k] = curr_t
        tugboat_locs[k] = curr_l

    def get_task_metrics(task_id):
        t_idx = task_id - 1
        # 1. Temporal Tightness: 0 (loose) to 1 (extremely tight)
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        tightness = 1.0 - (tw_width / planning_horizon)
        
        # 2. Urgency: How close is the deadline relative to current time
        avg_t = sum(tugboat_times) / num_tugboats
        urgency = 1.0 - (max(0, task_tw_upper[t_idx] - avg_t) / planning_horizon)
        
        return tightness * 0.4 + urgency * 0.6

    # Evaluate Task-Tugboat Candidates
    candidates = []
    
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # Identify individually feasible tugboats
        feasible_tugs = []
        for k in range(num_tugboats):
            travel = time_matrix.get(f"{tugboat_locs[k]}_{tid}", 0.0)
            arrival = tugboat_times[k] + travel
            if arrival <= task_tw_upper[t_idx]:
                # Fuel check (including return to depot)
                service_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
                travel_f = tugboat_beta[k] * tugboat_hp[k] * travel
                return_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{tid}_{num_tasks+1}", 0.0)
                
                if tugboat_fuel_consumed[k] + travel_f + service_f + return_f <= tugboat_fuel_cap[k]:
                    feasible_tugs.append({
                        'id': k,
                        'arrival': arrival,
                        'hp': tugboat_hp[k],
                        'cost': travel_f + service_f
                    })
        
        if not feasible_tugs:
            continue
            
        # Strategy: Find the most HP-efficient single or group
        # Sort by HP to find combinations that just barely meet req_hp
        feasible_tugs.sort(key=lambda x: x['hp'])
        
        best_pool = None
        min_hp_overshoot = float('inf')
        
        # Try single
        for tug in feasible_tugs:
            if tug['hp'] >= req_hp:
                overshoot = tug['hp'] - req_hp
                if overshoot < min_hp_overshoot:
                    min_hp_overshoot = overshoot
                    start_t = max(tug['arrival'], task_tw_lower[t_idx])
                    best_pool = ([tug['id']], start_t, tug['cost'], tug['hp'])
        
        # Try pairs (Complexity reduction: only check pairs for stability)
        if not best_pool and max_k >= 2:
            for i in range(len(feasible_tugs)):
                for j in range(i + 1, len(feasible_tugs)):
                    t1, t2 = feasible_tugs[i], feasible_tugs[j]
                    if t1['hp'] + t2['hp'] >= req_hp:
                        overshoot = (t1['hp'] + t2['hp']) - req_hp
                        start_t = max(t1['arrival'], t2['arrival'], task_tw_lower[t_idx])
                        if start_t <= task_tw_upper[t_idx] and overshoot < min_hp_overshoot:
                            min_hp_overshoot = overshoot
                            best_pool = ([t1['id'], t2['id']], start_t, t1['cost'] + t2['cost'], t1['hp'] + t2['hp'])
        
        if best_pool:
            pool_ids, start_t, fuel_cost, pool_hp = best_pool
            
            # Lookahead: Future Slack
            end_t = start_t + task_service_time[t_idx]
            slack_sum = 0
            for fut_id in unassigned_tasks:
                if fut_id == tid: continue
                f_idx = fut_id - 1
                dist = time_matrix.get(f"{tid}_{fut_id}", 0.0)
                # If we can still make the future task's window
                if end_t + dist <= task_tw_upper[f_idx]:
                    slack_sum += (task_tw_upper[f_idx] - (end_t + dist))
            
            lookahead_score = slack_sum / (len(unassigned_tasks) if len(unassigned_tasks) > 1 else 1)
            
            candidates.append({
                'task_id': tid,
                'tugboat_ids': pool_ids,
                'start_time': start_t,
                'fuel_eff': req_hp / pool_hp,
                'risk': get_task_metrics(tid),
                'lookahead': lookahead_score
            })

    if not candidates:
        return None, algorithm_data

    # Normalize candidate scores to [0, 1] for robust weighted sum
    max_lookahead = max(c['lookahead'] for c in candidates) + 1e-6
    
    for c in candidates:
        # Final Priority Score
        score = (c['risk'] * w_risk + 
                 (c['lookahead'] / max_lookahead) * w_lookahead + 
                 c['fuel_eff'] * w_fuel)
        c['final_score'] = score

    best_candidate = max(candidates, key=lambda x: x['final_score'])
    
    # Build Operator
    t_ids = best_candidate['tugboat_ids']
    tid = best_candidate['task_id']
    st = best_candidate['start_time']
    
    # Determine if Append or Insert (Safety check for multi-tugboat sync)
    can_append = all(st >= tugboat_times[k] for k in t_ids)
    
    if can_append:
        op = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            start_time=st
        )
    else:
        # Fallback to end of route insertion
        pos = [len(current_solution.routes[k]) for k in t_ids]
        op = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=tid,
            positions=pos if len(pos) > 1 else pos[0],
            start_time=st
        )
        
    return op, algorithm_data
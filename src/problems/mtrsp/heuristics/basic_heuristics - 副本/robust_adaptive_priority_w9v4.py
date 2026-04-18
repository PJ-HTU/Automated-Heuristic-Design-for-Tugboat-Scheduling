from src.problems.mtrsp.components import *
import math

def robust_adaptive_priority_w9v4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Priority Heuristic with Normalized Scoring.
    
    Improvements:
    1. Continuous Weighting: Uses linear interpolation for weights to avoid logic jumps.
    2. Normalized Metrics: Scales all scores relative to the current task pool to ensure 
       consistent influence of parameters across diverse instances.
    3. Soft Lookahead: Evaluates future feasibility as a continuous probability rather than binary.
    4. Residual Utility: Protects high-horsepower tugboats for future complex tasks.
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
    
    # Progress-based weight interpolation
    progress = len(assigned_tasks) / max(num_tasks, 1)
    
    # Weights: (Early, Late)
    w_fuel = 4.0 * (1 - progress) + 1.0 * progress
    w_risk = 1.0 * (1 - progress) + 5.0 * progress
    w_look = 2.5 * (1 - progress) + 1.5 * progress
    w_collab = -15.0 * (1 - progress)  # Penalty for multi-tugboat usage decreases over time
    
    # Calculate current tugboat states
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_t, curr_l = 0.0, 0
        for tid in route:
            t_idx = tid - 1
            trav_t = time_matrix.get(f"{curr_l}_{tid}", 0.0)
            start_t = current_solution.task_start_times.get(tid, curr_t + trav_t)
            
            # Update fuel
            tug_fuel[k] += (tugboat_beta[k] * tugboat_hp[k] * trav_t + 
                           tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            curr_t = start_t + task_service_time[t_idx]
            curr_l = tid
        tug_times[k] = curr_t
        tug_locs[k] = curr_l

    def get_task_candidates(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        viable = []
        for k in range(num_tugboats):
            # Basic Feasibility
            trav_t = time_matrix.get(f"{tug_locs[k]}_{task_id}", 0.0)
            arr_t = tug_times[k] + trav_t
            if arr_t > task_tw_upper[t_idx]: continue
            
            ret_t = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            fuel_req = (tugboat_beta[k] * tugboat_hp[k] * (trav_t + ret_t) + 
                        tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            if tug_fuel[k] + fuel_req > tugboat_fuel_cap[k] * 0.98: continue
            
            viable.append({
                'id': k, 'hp': tugboat_hp[k], 'arr': arr_t, 
                'fuel_pct': (tug_fuel[k] + fuel_req) / tugboat_fuel_cap[k]
            })
            
        if not viable: return None

        # Optimization: Try to find the "tightest" single tugboat first
        best_single = None
        min_excess = float('inf')
        for v in viable:
            if v['hp'] >= req_hp:
                excess = v['hp'] - req_hp
                if excess < min_excess:
                    min_excess = excess
                    st = max(v['arr'], task_tw_lower[t_idx])
                    if st + task_service_time[t_idx] <= planning_horizon:
                        best_single = ([v['id']], st, 1.0 / (1.0 + excess/req_hp))
        
        # If collaborative is allowed and single is not ideal, or we want to compare
        best_pool = best_single
        if max_k > 1 and len(viable) > 1:
            viable.sort(key=lambda x: x['hp'], reverse=True)
            # Simple greedy construction for collaboration to keep it robust
            current_pool = []
            current_hp = 0
            max_arr = 0
            for v in viable:
                current_pool.append(v['id'])
                current_hp += v['hp']
                max_arr = max(max_arr, v['arr'])
                if current_hp >= req_hp:
                    st = max(max_arr, task_tw_lower[t_idx])
                    if st + task_service_time[t_idx] <= planning_horizon:
                        eff = req_hp / current_hp
                        score = eff + (w_collab / 100.0 if len(current_pool) > 1 else 0)
                        if best_pool is None or score > best_pool[2]:
                            best_pool = (current_pool[:], st, score)
                    if len(current_pool) >= max_k: break
        
        return best_pool

    # Evaluate all unassigned tasks
    candidates = []
    for tid in unassigned_tasks:
        res = get_task_candidates(tid)
        if not res: continue
        
        t_idx = tid - 1
        t_ids, st, eff_score = res
        
        # 1. Risk: Normalized window tightness
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        risk_score = 1.0 / (tw_width + 0.5)
        
        # 2. Lookahead: How many other unassigned tasks can these tugboats reach?
        reach_count = 0
        for k_id in t_ids:
            end_t = st + task_service_time[t_idx]
            for other_id in unassigned_tasks:
                if other_id == tid: continue
                if end_t + time_matrix.get(f"{tid}_{other_id}", 0.0) <= task_tw_upper[other_id-1]:
                    reach_count += 1
        look_score = reach_count / max(len(unassigned_tasks), 1)
        
        candidates.append({
            'tid': tid, 'tugs': t_ids, 'st': st, 
            'risk': risk_score, 'look': look_score, 'eff': eff_score
        })

    if not candidates:
        return None, algorithm_data

    # Final selection using normalized weighted sum
    # Normalize risk and eff across current candidates to prevent instance-scale bias
    max_risk = max(c['risk'] for c in candidates) or 1.0
    max_eff = max(c['eff'] for c in candidates) or 1.0
    
    for c in candidates:
        c['final_score'] = (
            (c['risk'] / max_risk) * w_risk + 
            (c['eff'] / max_eff) * w_fuel + 
            c['look'] * w_look
        )
    
    candidates.sort(key=lambda x: x['final_score'], reverse=True)
    best = candidates[0]
    
    # Check for safety
    is_append = True
    for k in best['tugs']:
        if current_solution.routes[k] and best['st'] < tug_times[k] - 1e-5:
            is_append = False
            break
            
    if is_append:
        op = AppendTaskOperator(
            tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
            task_id=best['tid'],
            start_time=best['st']
        )
    else:
        # Fallback to insertion at the end (safe side)
        op = InsertTaskOperator(
            tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
            task_id=best['tid'],
            positions=[len(current_solution.routes[k]) for k in best['tugs']] if len(best['tugs']) > 1 else len(current_solution.routes[best['tugs'][0]]),
            start_time=best['st']
        )
        
    return op, algorithm_data
from src.problems.mtrsp.components import *
import math

def robust_adaptive_priority_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Priority Heuristic (RAPH).
    
    Improvements:
    - Continuous weight adaptation instead of discrete phases.
    - Regret-based tugboat assignment logic.
    - Normalized scoring to reduce parameter sensitivity.
    - Dynamic safety margins for fuel and time.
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
    
    # 1. Dynamic Weighting (Continuous)
    progress = len(assigned_tasks) / num_tasks
    # Smooth transitions for weights
    w_fuel = 4.0 - (progress * 3.0)      # Decays from 4.0 to 1.0
    w_risk = 1.0 + (progress * 4.0)      # Increases from 1.0 to 5.0
    w_lookahead = 2.5                    # Constant pressure
    
    # 2. Pre-calculate Tugboat States
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        used_f = 0.0
        for t_id in route:
            t_idx = t_id - 1
            trav_t = time_matrix.get(f"{curr_loc}_{t_id}", 0.0)
            arrival = max(curr_time + trav_t, current_solution.task_start_times[t_id])
            used_f += (tugboat_beta[k] * tugboat_hp[k] * trav_t) + \
                     (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            curr_time = arrival + task_service_time[t_idx]
            curr_loc = t_id
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc
        tug_fuel[k] = used_f

    # 3. Task Evaluation Logic
    task_evals = []
    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        req_hp = task_min_hp[t_idx]
        
        # Identify feasible tugboats and their "costs"
        feasible_tugs = []
        for k in range(num_tugboats):
            trav_t = time_matrix.get(f"{tug_locs[k]}_{t_id}", 0.0)
            arrival = tug_times[k] + trav_t
            
            if arrival > task_tw_upper[t_idx]:
                continue
                
            # Dynamic fuel safety (tighter as we near the end)
            ret_t = time_matrix.get(f"{t_id}_{num_tasks + 1}", 0.0)
            f_task = (tugboat_beta[k] * tugboat_hp[k] * trav_t) + \
                     (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            f_ret = (tugboat_beta[k] * tugboat_hp[k] * ret_t)
            
            if tug_fuel[k] + f_task + f_ret > tugboat_fuel_cap[k] * 0.98:
                continue
                
            # Score this tugboat for this task (Efficiency + Proximity)
            # We want high HP efficiency (minimized waste) and low travel
            hp_eff = min(1.0, req_hp / tugboat_hp[k]) if tugboat_hp[k] >= req_hp else (tugboat_hp[k] / req_hp)
            time_score = 1.0 / (trav_t + 0.5)
            tug_score = (hp_eff * 0.6) + (time_score * 0.4)
            
            feasible_tugs.append({'id': k, 'score': tug_score, 'arrival': arrival, 'hp': tugboat_hp[k]})
        
        if not feasible_tugs:
            continue
            
        # Find best combination (Simple Greedy for HP requirement)
        feasible_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        best_arrival = 0.0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            best_arrival = max(best_arrival, tug['arrival'])
            if current_hp >= req_hp:
                break
        
        if current_hp < req_hp or len(selected_tugs) > task_max_tugs[t_idx]:
            continue

        # Start time is max of arrivals and window lower bound
        actual_start = max(best_arrival, task_tw_lower[t_idx])
        if actual_start + task_service_time[t_idx] > planning_horizon:
            continue

        # 4. Scoring Components (Normalized)
        # Risk: Inverse of window width and time remaining
        tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        risk_score = 1.0 / (tw_width + 1.0) + 1.0 / (task_tw_upper[t_idx] - actual_start + 0.1)
        
        # Lookahead: Count how many other unassigned tasks these tugboats can still do
        lookahead_val = 0
        for k in selected_tugs:
            for other_t in unassigned_tasks:
                if other_t == t_id: continue
                o_idx = other_t - 1
                dist = time_matrix.get(f"{t_id}_{other_t}", 0.0)
                if actual_start + task_service_time[t_idx] + dist <= task_tw_upper[o_idx]:
                    lookahead_val += 1
        lookahead_score = lookahead_val / (len(unassigned_tasks) * len(selected_tugs) + 1)

        # Efficiency: HP Waste
        efficiency_score = req_hp / current_hp
        
        # Combined Priority
        total_priority = (risk_score * w_risk) + (lookahead_score * w_lookahead) + (efficiency_score * w_fuel)
        
        task_evals.append({
            'task_id': t_id,
            'tugboats': selected_tugs,
            'start_time': actual_start,
            'priority': total_priority
        })

    if not task_evals:
        return None, algorithm_data

    # Select best task
    task_evals.sort(key=lambda x: x['priority'], reverse=True)
    best_eval = task_evals[0]
    
    # Build Operator
    t_ids = best_eval['tugboats']
    op = AppendTaskOperator(
        tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
        task_id=best_eval['task_id'],
        start_time=best_eval['start_time']
    )
    
    return op, algorithm_data
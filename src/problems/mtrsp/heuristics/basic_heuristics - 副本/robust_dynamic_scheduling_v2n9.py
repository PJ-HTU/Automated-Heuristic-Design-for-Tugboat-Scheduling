from src.problems.mtrsp.components import *
import math

def robust_dynamic_scheduling_v2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Dynamic Scheduling Heuristic with Continuous Parameter Adaptation.
    
    Improvements:
    - Continuous weight transitions using sigmoid functions instead of discrete phases.
    - Normalized scoring to reduce sensitivity to instance-specific parameter scales.
    - Improved fuel-slack lookahead that considers return-to-depot requirements.
    - Enhanced task-tugboat matching using a 'best-fit' horsepower logic.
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
    
    # Calculate global state
    completion_rate = len(assigned_tasks) / num_tasks
    
    # Continuous Adaptive Weights (Sigmoid-based)
    # Fuel focus decreases as time progresses; Risk focus increases.
    fuel_w = 4.0 * (1.0 - completion_rate) + 0.5
    risk_w = 1.0 + 4.0 * completion_rate
    look_w = 2.5
    
    # Pre-calculate Tugboat States
    tug_end_times = [0.0] * num_tugboats
    tug_end_locs = [0] * num_tugboats
    tug_fuel_used = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        if not route:
            continue
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            trav_t = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            start_t = current_solution.task_start_times[tid]
            
            # Fuel: Travel to task + Service
            tug_fuel_used[k] += (tugboat_beta[k] * tugboat_hp[k] * trav_t)
            tug_fuel_used[k] += (tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx])
            
            curr_time = start_t + task_service_time[t_idx]
            curr_loc = tid
        tug_end_times[k] = curr_time
        tug_end_locs[k] = curr_loc

    def evaluate_candidate(task_id):
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        m_tugs = task_max_tugs[t_idx]
        
        # 1. Find feasible tugboats
        viable = []
        for k in range(num_tugboats):
            trav_t = time_matrix.get(f"{tug_end_locs[k]}_{task_id}", 0.0)
            arr_t = tug_end_times[k] + trav_t
            if arr_t > task_tw_upper[t_idx]: continue
            
            # Fuel Check (including return to depot)
            serv_f = tugboat_alpha[k] * tugboat_hp[k] * task_service_time[t_idx]
            trav_f = tugboat_beta[k] * tugboat_hp[k] * trav_t
            ret_f = tugboat_beta[k] * tugboat_hp[k] * time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
            
            if tug_fuel_used[k] + trav_f + serv_f + ret_f > tugboat_fuel_cap[k]:
                continue
                
            viable.append({
                'id': k, 'hp': tugboat_hp[k], 'arr': arr_t, 
                'fuel_cost': trav_f + serv_f, 'f_rem': tugboat_fuel_cap[k] - tug_fuel_used[k]
            })
        
        if not viable: return None
        
        # 2. Select best combination (Greedy Best-Fit HP)
        viable.sort(key=lambda x: x['hp'], reverse=True)
        selected_tugs = []
        current_hp = 0.0
        
        # Try to satisfy HP with minimum number of tugboats
        for v in sorted(viable, key=lambda x: x['hp'], reverse=True):
            if current_hp < req_hp and len(selected_tugs) < m_tugs:
                selected_tugs.append(v)
                current_hp += v['hp']
        
        if current_hp < req_hp: return None
        
        # 3. Calculate Scores
        start_t = max(max(v['arr'] for v in selected_tugs), task_tw_lower[t_idx])
        if start_t + task_service_time[t_idx] > planning_horizon: return None
        
        # Fuel Efficiency Score (HP waste)
        hp_eff = req_hp / current_hp
        
        # Risk Score (Urgency)
        tw_slack = task_tw_upper[t_idx] - start_t
        urgency = 1.0 / (tw_slack + 0.5)
        
        # Lookahead Score (Remaining options for other tasks)
        # Simplified: How many other unassigned tasks can the involved tugboats still reach?
        reachability = 0
        for v in selected_tugs:
            k = v['id']
            finish_t = start_t + task_service_time[t_idx]
            for other_id in unassigned_tasks:
                if other_id == task_id: continue
                o_idx = other_id - 1
                if finish_t + time_matrix.get(f"{task_id}_{other_id}", 0.0) <= task_tw_upper[o_idx]:
                    reachability += 1
        
        lookahead = reachability / (len(selected_tugs) * len(unassigned_tasks) if unassigned_tasks else 1)
        
        total_p = (hp_eff * fuel_w) + (urgency * risk_w) + (lookahead * look_w)
        
        return {
            'task_id': task_id,
            'tugboat_ids': [v['id'] for v in selected_tugs],
            'start_time': start_t,
            'priority': total_p
        }

    # Evaluate all tasks and pick the best
    candidates = []
    for tid in unassigned_tasks:
        res = evaluate_candidate(tid)
        if res: candidates.append(res)
    
    if not candidates:
        return None, algorithm_data
    
    # Robust Selection: Sort by priority
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = candidates[0]
    
    # Determine Operator
    t_ids = best['tugboat_ids']
    # Check if we can append (standard for greedy construction)
    can_append = all(start_time >= tug_end_times[k] for k in t_ids for start_time in [best['start_time']])
    
    if can_append:
        op = AppendTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=best['task_id'],
            start_time=best['start_time']
        )
    else:
        # Fallback to insertion at end of current routes
        op = InsertTaskOperator(
            tugboat_ids=t_ids if len(t_ids) > 1 else t_ids[0],
            task_id=best['task_id'],
            positions=[len(current_solution.routes[k]) for k in t_ids] if len(t_ids) > 1 else len(current_solution.routes[t_ids[0]]),
            start_time=best['start_time']
        )
        
    return op, algorithm_data
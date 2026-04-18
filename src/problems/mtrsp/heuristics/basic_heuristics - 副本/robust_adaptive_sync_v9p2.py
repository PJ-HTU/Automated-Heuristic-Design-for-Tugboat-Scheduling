from src.problems.mtrsp.components import *
import math

def robust_adaptive_sync_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Adaptive Synchronization Heuristic.
    
    Improvements:
    - Continuous weight adaptation instead of discrete phases.
    - Normalized scoring to reduce sensitivity to instance units/scales.
    - Slack-aware tugboat selection to preserve future flexibility.
    - Explicit wait-time minimization to improve route density.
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
    
    # Initialize/Update algorithm data
    if 'iteration' not in algorithm_data:
        algorithm_data['iteration'] = 0
    algorithm_data['iteration'] += 1
    
    # Calculate continuous progress (0.0 to 1.0)
    progress = len(assigned_tasks) / num_tasks
    
    # Continuous weight adaptation (Sigmoid-like)
    # Fuel weight decreases, Risk weight increases as we progress
    fuel_w = 4.0 - (progress * 2.5)
    risk_w = 1.0 + (progress * 4.0)
    lookahead_w = 2.0
    wait_w = 1.5
    
    # Calculate current states of tugboats
    tug_times = [0.0] * num_tugboats
    tug_locs = [0] * num_tugboats
    tug_fuel_rem = [tugboat_fuel_cap[k] for k in range(num_tugboats)]
    
    for k in range(num_tugboats):
        route = current_solution.routes[k]
        curr_loc = 0
        curr_time = 0.0
        for tid in route:
            t_idx = tid - 1
            travel = time_matrix.get(f"{curr_loc}_{tid}", 0.0)
            start = current_solution.task_start_times[tid]
            duration = task_service_time[t_idx]
            
            # Fuel calc
            f_travel = tugboat_beta[k] * tugboat_hp[k] * travel
            f_service = tugboat_alpha[k] * tugboat_hp[k] * duration
            tug_fuel_rem[k] -= (f_travel + f_service)
            
            curr_time = start + duration
            curr_loc = tid
        tug_times[k] = curr_time
        tug_locs[k] = curr_loc

    def evaluate_task_tugboat_fit(task_id, tug_id):
        t_idx = task_id - 1
        loc_from = tug_locs[tug_id]
        travel_time = time_matrix.get(f"{loc_from}_{task_id}", 0.0)
        arrival = tug_times[tug_id] + travel_time
        
        if arrival > task_tw_upper[t_idx]:
            return None
            
        # Fuel check including return to depot
        return_travel = time_matrix.get(f"{task_id}_{num_tasks+1}", 0.0)
        f_req = (tugboat_beta[tug_id] * tugboat_hp[tug_id] * (travel_time + return_travel) +
                 tugboat_alpha[tug_id] * tugboat_hp[tug_id] * task_service_time[t_idx])
        
        if f_req > tug_fuel_rem[tug_id] * 0.98: # 2% safety buffer
            return None
            
        wait_time = max(0, task_tw_lower[t_idx] - arrival)
        slack = task_tw_upper[t_idx] - arrival
        
        return {
            'tug_id': tug_id,
            'arrival': arrival,
            'wait': wait_time,
            'slack': slack,
            'fuel_cons': f_req,
            'hp': tugboat_hp[tug_id]
        }

    candidates = []
    for tid in unassigned_tasks:
        t_idx = tid - 1
        feasible_tugs = []
        for kid in range(num_tugboats):
            fit = evaluate_task_tugboat_fit(tid, kid)
            if fit:
                feasible_tugs.append(fit)
        
        if not feasible_tugs:
            continue
            
        # Try to find best combination
        feasible_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        best_combo = None
        min_combo_cost = float('inf')
        
        # Check single tugboats
        for fit in feasible_tugs:
            if fit['hp'] >= task_min_hp[t_idx]:
                start_time = max(fit['arrival'], task_tw_lower[t_idx])
                # Scoring for single: excess HP penalty + wait time penalty
                score = (fit['hp'] - task_min_hp[t_idx]) * 0.1 + fit['wait'] * wait_w
                if score < min_combo_cost:
                    min_combo_cost = score
                    best_combo = ([fit['tug_id']], start_time)
        
        # Check multi-tugboats (simple greedy pairing to keep it stable)
        if not best_combo and task_max_tugs[t_idx] > 1:
            current_hp = 0
            selected_tugs = []
            max_arrival = 0
            for fit in sorted(feasible_tugs, key=lambda x: x['wait']):
                selected_tugs.append(fit['tug_id'])
                current_hp += fit['hp']
                max_arrival = max(max_arrival, fit['arrival'])
                if current_hp >= task_min_hp[t_idx]:
                    if len(selected_tugs) <= task_max_tugs[t_idx]:
                        start_time = max(max_arrival, task_tw_lower[t_idx])
                        if start_time <= task_tw_upper[t_idx]:
                            best_combo = (selected_tugs, start_time)
                    break
        
        if best_combo:
            # Global task priority score
            # 1. Risk: Narrowness of window
            tw_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
            risk_score = 10.0 / (tw_width + 0.5)
            
            # 2. Urgency: How soon it must start
            urgency_score = 10.0 / (task_tw_upper[t_idx] - min(tug_times) + 1.0)
            
            # 3. Efficiency: HP waste
            total_hp = sum(tugboat_hp[k] for k in best_combo[0])
            eff_score = task_min_hp[t_idx] / total_hp
            
            priority = (risk_score * risk_w) + (urgency_score * lookahead_w) + (eff_score * fuel_w)
            
            candidates.append({
                'task_id': tid,
                'tugboats': best_combo[0],
                'start_time': best_combo[1],
                'priority': priority
            })

    if not candidates:
        return None, algorithm_data

    # Selection: Best priority with a small tie-breaker for earlier start times
    candidates.sort(key=lambda x: (-x['priority'], x['start_time']))
    best = candidates[0]
    
    # Consistency Check: Use Append if possible (cleaner), else Insert
    is_append = True
    for kid in best['tugboats']:
        if current_solution.routes[kid] and best['start_time'] < tug_times[kid] - 1e-6:
            is_append = False
            break
            
    if is_append:
        op = AppendTaskOperator(
            tugboat_ids=best['tugboats'] if len(best['tugboats']) > 1 else best['tugboats'][0],
            task_id=best['task_id'],
            start_time=best['start_time']
        )
    else:
        # Find insertion positions
        pos_list = []
        for kid in best['tugboats']:
            route = current_solution.routes[kid]
            pos = len(route)
            for i, tid in enumerate(route):
                if best['start_time'] < current_solution.task_start_times[tid]:
                    pos = i
                    break
            pos_list.append(pos)
        
        op = InsertTaskOperator(
            tugboat_ids=best['tugboats'] if len(best['tugboats']) > 1 else best['tugboats'][0],
            task_id=best['task_id'],
            positions=pos_list if len(pos_list) > 1 else pos_list[0],
            start_time=best['start_time']
        )
        
    return op, algorithm_data
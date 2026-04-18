from src.problems.mtrsp_md.components import *
import math

def robust_resource_aware_v3f1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Heuristic (RRA).
    
    Reduces performance variance by using normalized scoring and a multi-criteria 
    tugboat selection logic that accounts for resource opportunity costs.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alphas = problem_state['tugboat_alpha']
    tug_betas = problem_state['tugboat_beta']
    tug_bases = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task entrance
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service at task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid) # Current position is task exit
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Pre-calculate global stats for normalization
    avg_duration = sum(task_durations) / num_tasks if num_tasks > 0 else 1.0
    
    # Evaluate all uncompleted tasks to find the best global fit
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Efficiency metric: travel + wait time
            idle_time = start_time - tug['time']
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'idle': idle_time, 'travel': time_matrix[travel_key],
                'hp_match': abs(tug['hp'] - task_hp_req[t_idx]/task_max_vessels[t_idx])
            })

        if not feasible_tugs: continue

        # Resource Slack Calculation (RSI)
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Tugboat Selection: Sort by efficiency and HP matching to save large tugs
        feasible_tugs.sort(key=lambda x: (x['idle'], x['hp_match']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Valid Coalition Found
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # --- Scoring Components (Normalized 0.0 to 1.0) ---
        
        # 1. Criticality: RSI and Time Window Tightness
        # RSI < 1.0 is extremely critical. RSI > 3.0 is safe.
        crit_score = 1.0 / (1.0 + rsi)
        
        # 2. Urgency: Normalized position in time window
        tw_range = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
        urgency = 1.0 - ((task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Efficiency: Normalized cost of travel and idle time
        avg_idle = sum(t['idle'] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 - (avg_idle / (horizon * 0.5))
        
        # 4. Resource Fit: How much "excess" HP are we wasting?
        hp_waste_ratio = current_hp / (task_hp_req[t_idx] + 1e-6)
        fit_score = 1.0 / hp_waste_ratio
        
        # 5. Base Balance Penalty
        base_pen = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not tug_states[k_id]['in_use']:
                b_idx = abs(tug_bases[k_id]) - 1
                base_pen += (base_usage[tug_bases[k_id]] + 1) / base_caps[b_idx]

        # Weighted Sum (Weights tuned for stability)
        # Priority: Criticality > Urgency > Efficiency > Fit
        total_score = (crit_score * 4.0) + (urgency * 3.0) + (efficiency * 2.0) + (fit_score * 1.0) - (base_pen * 0.5)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
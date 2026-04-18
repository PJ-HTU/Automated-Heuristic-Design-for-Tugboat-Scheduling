from src.problems.mtrsp_md.components import *
import math

def dynamic_bottleneck_resilience_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Bottleneck Resilience Heuristic (DBR).
    
    Reduces performance variance by:
    1. Scaling scoring weights based on instance-specific statistics (Slack and Tightness).
    2. Implementing a Regret-aware tugboat selection that considers HP efficiency.
    3. Using a dynamic search breadth based on task completion rates.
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

    # 2. Instance Statistics for Adaptive Weighting
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    completion_rate = problem_state.get('Task Completion Rate', 0.0)

    # 3. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 4. Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 5. Adaptive Search and Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort by urgency and HP demand. 
    # Dynamic search limit: explore more when few tasks are left.
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    search_limit = max(15, int(len(uncompleted) * (1.1 - completion_rate)))
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path and fuel check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Efficiency metric: travel + fuel slack
            fuel_efficiency = (tug['fuel'] + f_req) / tug_fuel_cap[k]
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_eff': fuel_efficiency,
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Sort tugboats by travel time and HP fit (minimize wasted large tugs)
        # We prefer tugs that are already in use to save base capacity
        feasible_tugs.sort(key=lambda x: (not x['is_new'], x['travel_time'], x['hp']))
        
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
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Logic with Adaptive Weights
        # RSI: Lower slack means higher priority
        rsi_val = sum(t['hp'] for t in feasible_tugs) / (task_hp_req[t_idx] + 1e-6)
        
        # 1. Bottleneck Score (Weighted by Resource Slack)
        bottleneck_weight = 12.0 / (resource_slack + 0.1)
        b_score = bottleneck_weight / (rsi_val + 0.5)
        
        # 2. Urgency Score (Weighted by Time Window Tightness)
        urgency_weight = 8.0 * (1.0 + (1.0 - tw_tightness))
        u_score = urgency_weight * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Spatio-temporal Efficiency
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        e_score = -5.0 * (avg_travel / horizon)
        
        # 4. Resource Matching (Wasted HP penalty)
        hp_waste = (current_hp - task_hp_req[t_idx]) / (task_hp_req[t_idx] + 1e-6)
        w_score = -2.0 * hp_waste
        
        # 5. Base Usage Penalty
        p_score = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_idx = abs(tug_bases[st['id']]) - 1
                usage_ratio = base_usage[tug_bases[st['id']]] / base_caps[b_idx]
                p_score -= 4.0 * (usage_ratio ** 2)

        total_score = b_score + u_score + e_score + w_score + p_score
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
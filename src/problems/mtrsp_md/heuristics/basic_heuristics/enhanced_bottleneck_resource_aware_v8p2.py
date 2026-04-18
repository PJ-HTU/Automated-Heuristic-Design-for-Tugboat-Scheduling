from src.problems.mtrsp_md.components import *
import math

def enhanced_bottleneck_resource_aware_v8p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Enhanced Bottleneck Resource-Aware Heuristic (EBRA).
    
    Reduces performance variance by dynamically adjusting scoring weights based on 
    instance statistics and employing a more robust resource-matching logic.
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
    
    # Instance Statistics for Adaptive Weighting
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    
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
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Adaptive Search Window: Evaluate more tasks if the problem is dense
    search_limit = max(15, int(num_tasks * 0.2))
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:search_limit]
    
    # Adaptive Weights based on instance characteristics
    w_bottleneck = 12.0 / (resource_slack + 0.1)
    w_urgency = 8.0 * (1.5 - tw_tightness)
    w_efficiency = 4.0
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (Mandatory for origin return)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                    (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Efficiency metric: fuel per HP provided (favor right-sized tugs)
            efficiency_metric = f_req / (tug_hp[k] + 1)
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'eff': efficiency_metric,
                'is_new': 0 if routes[k] else 1
            })

        if not feasible_tugs: continue

        # Calculate Task Resource Scarcity (RSI)
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        if total_hp_available < task_hp_req[t_idx]: continue
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Coalition Building: Prioritize efficiency but balance with HP needs
        # We sort by a mix of arrival time and efficiency
        feasible_tugs.sort(key=lambda x: (max(x['arr'], task_tw_lower[t_idx]), x['eff']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scored Components
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Bottleneck Score: Tasks with fewer available resources get priority
        b_score = w_bottleneck / (rsi + 0.1)
        
        # 2. Urgency Score: Normalized time window pressure
        tw_range = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
        urgency = (task_tw_upper[t_idx] - sync_start) / tw_range
        u_score = w_urgency * (1.0 - urgency)
        
        # 3. Efficiency Score: Weighted average travel time
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        e_score = -w_efficiency * (avg_travel / (horizon / 4.0))
        
        # 4. Base Balance: Penalize using the last vessel from a base
        balance_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_id = tug_bases[st['id']]
                rem_cap = base_caps[abs(b_id)-1] - base_usage[b_id]
                if rem_cap <= 1:
                    balance_penalty += 5.0
                else:
                    balance_penalty += 1.0 / rem_cap

        total_score = b_score + u_score + e_score - balance_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
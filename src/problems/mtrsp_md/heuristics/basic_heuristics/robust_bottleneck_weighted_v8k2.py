from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_weighted_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Weighted Heuristic (RBW).
    
    Improves stability by normalizing the Resource Slack Index (RSI) relative to 
    reachable tugboats and adaptively weighting urgency and efficiency based 
    on instance-level statistics.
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

    # Instance Statistics for adaptive weighting
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    geo_dispersion = problem_state.get('Task Geographic Dispersion', 0.5)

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
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 4. Evaluation with Adaptive Scoring
    best_op = None
    max_score = -float('inf')
    
    # Prioritize by a mix of deadline and requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Search window: larger than v2m9 to ensure stability in sparse instances
    search_limit = min(len(uncompleted), 30)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['is_active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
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
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'is_active': tug['is_active'],
                'fuel_efficiency': (time_matrix[travel_key] * tug_betas[k] * tug['hp']) / tug['hp']
            })

        if not feasible_tugs: continue

        # Local RSI: Only reachable HP matters
        local_hp_pool = sum(t['hp'] for t in feasible_tugs)
        local_rsi = local_hp_pool / (task_hp_req[t_idx] + 1e-6)
        
        # Collaborative Selection: Multi-criteria sort
        # 1. Favor active tugboats (save base departures)
        # 2. Favor low travel time
        # 3. Favor fuel efficiency per HP
        feasible_tugs.sort(key=lambda x: (not x['is_active'], x['travel_time'], x['fuel_efficiency']))
        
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
        
        # --- Adaptive Scoring ---
        # RSI Score: Higher when resources are scarce (Local RSI < 2.0)
        rsi_score = 15.0 / (local_rsi + 0.1)
        
        # Urgency Score: Scaled by instance tightness
        urgency_weight = 8.0 if tw_tightness < 0.3 else 4.0
        urgency_score = urgency_weight * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # Efficiency Score: Scaled by geographic dispersion
        efficiency_weight = -3.0 if geo_dispersion > 0.6 else -1.5
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = efficiency_weight * (avg_travel / horizon)
        
        # Base Deployment Penalty: Discourage using the last available slot of a base
        base_dep_penalty = 0.0
        for st in selected_tugs:
            if not st['is_active']:
                b_idx = abs(tug_bases[st['id']]) - 1
                remaining_cap = base_caps[b_idx] - base_usage[tug_bases[st['id']]]
                if remaining_cap <= 1:
                    base_dep_penalty += 2.0
        
        total_score = rsi_score + urgency_score + efficiency_score - base_dep_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
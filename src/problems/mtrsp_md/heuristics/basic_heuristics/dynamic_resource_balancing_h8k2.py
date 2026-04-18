from src.problems.mtrsp_md.components import *
import math

def dynamic_resource_balancing_h8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Resource Balancing (DRB).
    
    Reduces performance variance by implementing a regret-inspired task selection 
    logic and an adaptive coalition builder that preserves high-capacity resources.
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
    
    # Instance Statistics for Adaptation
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

    # 3. Calculate Tugboat States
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

    # 4. Evaluate Candidates
    task_candidates = []
    
    # Look at all uncompleted tasks to avoid missing global bottlenecks
    for tid in uncompleted:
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
                'fuel_inc': f_req,
                'is_new_departure': not tug['is_active']
            })

        if not feasible_tugs: continue

        # Best-Fit Coalition Building (Sort by HP descending to meet requirements with fewer vessels)
        # but prioritize lower HP if it suffices to save heavy tugs
        feasible_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
        selected_tugs = []
        curr_hp = 0.0
        max_arr = 0.0
        
        # Simple Best-Fit: Try to find the smallest HP that helps
        temp_tugs = sorted(feasible_tugs, key=lambda x: (x['arr'], x['hp']))
        for ft in temp_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            curr_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if curr_hp >= task_hp_req[t_idx]: break
            
        if curr_hp < task_hp_req[t_idx]: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Multi-factor Scoring
        # 1. Normalized Urgency (Higher weight if TW is tight)
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / (horizon + 1e-6)
        urgency_weight = 8.0 if tw_tightness < 0.3 else 5.0
        
        # 2. Resource Scarcity (RSI)
        rsi = sum(t['hp'] for t in feasible_tugs) / (task_hp_req[t_idx] + 1e-6)
        bottleneck_score = 15.0 / (rsi + 0.1)
        
        # 3. Efficiency (Travel + Fuel)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 - (avg_travel / (horizon / 2 + 1e-6))
        
        # 4. Base Load Balance
        base_load_penalty = 0.0
        for st in selected_tugs:
            if st['is_new_departure']:
                b_idx = abs(tug_bases[st['id']]) - 1
                base_load_penalty += (base_usage[tug_bases[st['id']]] / base_caps[b_idx]) * 2.0

        score = (urgency * urgency_weight) + bottleneck_score + (efficiency * 3.0) - base_load_penalty
        
        task_candidates.append({
            'op': AppendTaskOperator([t['id'] for t in selected_tugs], tid, sync_start),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # Sort candidates and return the best
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}
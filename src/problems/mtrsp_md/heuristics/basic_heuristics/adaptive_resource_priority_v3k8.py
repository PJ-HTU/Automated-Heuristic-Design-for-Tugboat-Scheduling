from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_priority_v3k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource Priority Heuristic (ARP).
    
    Improves stability by combining dynamic bottleneck identification with 
    a look-ahead resource scarcity metric and normalized spatio-temporal scoring.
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

    # 4. Global Context: Task Density (Stability helper)
    # Count how many uncompleted tasks overlap with each other
    task_density = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if not (task_tw_upper[t1-1] < task_tw_lower[t2-1] or task_tw_lower[t1-1] > task_tw_upper[t2-1]):
                count += 1
        task_density[t1] = count

    # 5. Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Evaluate candidates with a mix of urgency and density
    search_candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_density[x]))
    search_limit = min(len(search_candidates), 25)
    
    for tid in search_candidates[:search_limit]:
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
            
            # Look-ahead: How many other tasks can this tugboat reach?
            # (Simple proxy for tugboat versatility)
            versatility = 0
            for other_tid in uncompleted:
                if other_tid == tid: continue
                if f"{tid}_{other_tid}" in time_matrix: versatility += 1
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'versatility': versatility,
                'is_active': tug['is_active'],
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Resource Slack Index (RSI)
        total_hp_avail = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp_avail / (task_hp_req[t_idx] + 1e-6)
        
        # Coalition Building: Prioritize efficiency and preserve versatile tugs
        # Sort by: 1. Is already active (no new base slot), 2. Travel time, 3. Lower versatility
        feasible_tugs.sort(key=lambda x: (not x['is_active'], x['travel_time'], x['versatility']))
        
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
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Bottleneck: RSI and Density (higher = more critical)
        # Normalized RSI (0 to 1 range approx)
        bottleneck_score = 15.0 / (rsi + 0.1) + (task_density[tid] / len(uncompleted)) * 5.0
        
        # 2. Urgency: Time window tightness
        urgency_score = 10.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Efficiency: Normalized travel time
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -5.0 * (avg_travel / (horizon / 4.0))
        
        # 4. Resource Fit: Avoid using massive tugs for small tasks
        hp_waste_ratio = current_hp / (task_hp_req[t_idx] + 1e-6)
        fit_score = -2.0 * hp_waste_ratio
        
        # 5. Base Preservation: Penalty for using last capacity
        base_penalty = 0.0
        for st in selected_tugs:
            if not st['is_active']:
                b_idx = abs(st['b_id']) - 1
                remaining_cap = base_caps[b_idx] - base_usage[st['b_id']]
                if remaining_cap <= 1:
                    base_penalty += 4.0 # High penalty for last slot
                else:
                    base_penalty += 1.0

        total_score = bottleneck_score + urgency_score + efficiency_score + fit_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math

def robust_resource_aware_v3k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Heuristic (RRA).
    
    Reduces performance variance by incorporating look-ahead scarcity metrics, 
    regret-based urgency, and enhanced base-load balancing.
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
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Global Scarcity Context (Look-ahead)
    total_unmet_hp = sum(task_hp_req[t-1] for t in uncompleted)
    total_avail_hp_hours = sum(tug_hp[k] * (horizon - tug_states[k]['time']) for k in range(num_tugboats))
    global_tightness = total_unmet_hp / (total_avail_hp_hours / 2.0 + 1e-6) # Estimated factor of 2 for travel/windows

    # 5. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort by a robust priority: Combination of deadline and HP requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Evaluate more candidates to ensure stability across different distributions
    search_limit = min(len(uncompleted), 30)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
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
                'is_new_departure': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Sort tugs by efficiency: minimize travel time and fuel per HP
        feasible_tugs.sort(key=lambda x: (x['arr'], x['fuel_inc'] / (x['hp'] + 1e-6)))
        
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
        
        # A. Local Scarcity: How many tugs can reach this task?
        local_rsi = sum(t['hp'] for t in feasible_tugs) / (task_hp_req[t_idx] + 1e-6)
        scarcity_score = 15.0 / (local_rsi + 0.1)
        
        # B. Urgency: Regret-based (normalized by remaining time)
        time_to_deadline = task_tw_upper[t_idx] - sync_start
        urgency_score = 10.0 * math.exp(-time_to_deadline / (horizon * 0.2 + 1e-6))
        
        # C. Spatio-temporal Efficiency
        # Penalize long travel times and early arrival idle time
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        wait_time = max(0, task_tw_lower[t_idx] - max_arr)
        efficiency_score = -3.0 * (avg_travel + 0.5 * wait_time) / horizon
        
        # D. Base Balancing & Resource Preservation
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new_departure']:
                b_idx = abs(tug_bases[st['id']]) - 1
                usage_ratio = base_usage[tug_bases[st['id']]] / base_caps[b_idx]
                base_penalty += 4.0 * (usage_ratio ** 1.5)
            
            # Penalize using very high HP tugs for small tasks (preservation)
            if st['hp'] > 2.0 * (task_hp_req[t_idx] / len(selected_tugs)) and global_tightness > 0.5:
                base_penalty += 1.0

        total_score = scarcity_score + urgency_score + efficiency_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
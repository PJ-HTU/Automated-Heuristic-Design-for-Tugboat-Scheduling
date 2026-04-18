from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_priority_k9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource Priority Heuristic (ARP).
    
    This heuristic improves stability by using a global resource scarcity index 
    and a multi-criteria coalition selection process. It reduces variance by 
    balancing spatial efficiency with task-specific urgency and tugboat 
    specialization.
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

    # 3. Pre-calculate Tugboat States and Base Usage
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

    # 4. Global Scarcity Analysis (for stability across instances)
    # Identify which tasks are objectively harder to satisfy
    task_difficulty = {}
    for tid in uncompleted:
        t_idx = tid - 1
        compatible_tugs = sum(1 for k in range(num_tugboats) if tug_hp[k] >= (task_hp_req[t_idx] / task_max_vessels[t_idx]))
        # Combine compatibility with time window tightness
        tw_width = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) / horizon
        task_difficulty[tid] = 1.0 / (compatible_tugs + 1) + (1.0 - tw_width)

    # 5. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort candidates by difficulty and urgency
    uncompleted.sort(key=lambda x: task_difficulty[x], reverse=True)
    candidates = uncompleted[:15] # Narrower, more focused search window
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['is_active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatio-temporal checks
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            total_duration = start_time + task_durations[t_idx] + ret_time
            if total_duration > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Potential slack if this tug is chosen
            remaining_fuel_ratio = 1.0 - (tug['fuel'] + f_req) / tug_fuel_cap[k]
            remaining_time_ratio = 1.0 - total_duration / horizon
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'efficiency': tug['hp'] / (task_hp_req[t_idx] + 1e-6),
                'slack': remaining_fuel_ratio + remaining_time_ratio
            })

        if not feasible_tugs: continue

        # Multi-criteria Coalition Selection
        # Sort by: 1. Minimizing arrival time, 2. Preserving high-HP tugs for harder tasks
        feasible_tugs.sort(key=lambda x: (x['arr'], -x['slack']))
        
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
        
        # Scoring Logic
        # A. Global Difficulty Weight
        score = task_difficulty[tid] * 15.0
        
        # B. Temporal Urgency (Hyperbolic)
        time_slack = (task_tw_upper[t_idx] - sync_start) / horizon
        urgency = 1.0 / (time_slack + 0.05)
        score += urgency * 2.0
        
        # C. Resource Efficiency (avoiding HP overkill)
        hp_efficiency = task_hp_req[t_idx] / current_hp
        score += hp_efficiency * 5.0
        
        # D. Travel and Base Penalty
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        score -= (avg_travel / horizon) * 10.0
        
        for st in selected_tugs:
            if not tug_states[st['id']]['is_active']:
                b_idx = abs(tug_states[st['id']]['b_id']) - 1
                usage_ratio = base_usage[tug_states[st['id']]['b_id']] / base_caps[b_idx]
                score -= (usage_ratio ** 2) * 4.0

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math

def balanced_bottleneck_aware_h3k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Bottleneck-Aware Heuristic (BBAH).
    
    This heuristic improves stability by balancing task urgency, resource efficiency,
    and base load distribution. It uses a refined scoring system that accounts for
    tugboat versatility and future availability.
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

    # 3. Pre-calculate Task Overlap (Service Density)
    # This helps identify tasks in "congested" time slots
    overlap_count = {tid: 0 for tid in uncompleted}
    for t1 in uncompleted:
        for t2 in uncompleted:
            if t1 == t2: continue
            if not (task_tw_upper[t1-1] < task_tw_lower[t2-1] or task_tw_lower[t1-1] > task_tw_upper[t2-1]):
                overlap_count[t1] += 1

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

    # 5. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by a mix of urgency and difficulty
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Evaluate a reasonable candidate pool
    search_limit = min(len(uncompleted), 25)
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
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            fuel_for_task = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                            (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            fuel_return = (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_for_task + fuel_return > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_impact': (tug['fuel'] + fuel_for_task) / tug_fuel_cap[k],
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Resource Slack Index (RSI)
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Refined Coalition Building: Prefer efficiency and preserving big tugs
        # Sort by travel time and then by "fit" (don't use 5000hp for 1000hp req if 1200hp is available)
        feasible_tugs.sort(key=lambda x: (x['travel_time'], x['hp']))
        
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
        
        # Scoring Components
        # 1. Urgency (Normalized by horizon)
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # 2. Bottleneck (RSI + Service Density)
        bottleneck = 1.0 / (rsi + 0.1) + (overlap_count[tid] / num_tasks)
        
        # 3. Efficiency (Travel and Fuel)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        eff_score = 1.0 - (avg_travel / (horizon/2))
        
        # 4. Resource Preservation (Penalty for using "too much" HP)
        hp_waste = (current_hp - task_hp_req[t_idx]) / (current_hp + 1e-6)
        
        # 5. Base and Fuel Stability
        stability_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_idx = abs(tug_bases[st['id']]) - 1
                stability_penalty += 0.5 * (base_usage[tug_bases[st['id']]] / base_caps[b_idx])
            stability_penalty += 0.3 * (st['fuel_impact'] ** 2)

        # Weighted Total Score
        total_score = (8.0 * urgency) + (12.0 * bottleneck) + (5.0 * eff_score) - (3.0 * hp_waste) - (4.0 * stability_penalty)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
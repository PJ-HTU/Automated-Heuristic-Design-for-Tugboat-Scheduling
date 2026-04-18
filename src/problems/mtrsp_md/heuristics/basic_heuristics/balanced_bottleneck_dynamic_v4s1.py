from src.problems.mtrsp_md.components import *
import math

def balanced_bottleneck_dynamic_v4s1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Bottleneck Dynamic Heuristic (BBD).
    
    Improves stability by normalizing scoring metrics across different instance scales,
    implementing an opportunity-cost-aware tugboat selection, and using a 
    multi-criteria sorting logic to prioritize tasks.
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

    # 3. Pre-calculate Global Stats for Normalization
    avg_task_duration = sum(task_durations) / num_tasks if num_tasks > 0 else 1.0
    
    # 4. Determine Tugboat Status and Base Usage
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

    # 5. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Multi-criteria sorting for candidates: Deadline, then HP requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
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
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (Origin Return constraint)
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
                'fuel_leg': (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                            (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            })

        if not feasible_tugs: continue

        # Resource Slack Index (RSI) - How many tugboats can technically do this?
        total_potential_hp = sum(ft['hp'] for ft in feasible_tugs)
        rsi = total_potential_hp / (task_hp_req[t_idx] + 1e-6)
        
        # Opportunity-Cost-Aware Selection:
        # Sort by HP (ascending) to use smaller tugs first, and then by travel time
        feasible_tugs.sort(key=lambda x: (x['hp'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        total_travel = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            total_travel += ft['travel_time']
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Final timing
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # --- Normalized Scoring Logic ---
        # 1. Bottleneck Score: Higher for tasks with fewer resource options
        # Use log to dampen extreme RSI values
        bottleneck_score = 15.0 / (math.log(rsi + 1.1))
        
        # 2. Urgency Score: Normalized by horizon
        slack_ratio = (task_tw_upper[t_idx] - sync_start) / horizon
        urgency_score = 10.0 * (1.0 - max(0, slack_ratio))
        
        # 3. Efficiency Score: Average travel time relative to task duration
        avg_travel = total_travel / len(selected_tugs)
        efficiency_score = -5.0 * (avg_travel / (avg_task_duration + 1e-6))
        
        # 4. Resource Match Score: Penalize using significantly more HP than needed
        hp_overage_ratio = current_hp / (task_hp_req[t_idx] + 1e-6)
        match_score = -2.0 * hp_overage_ratio
        
        # 5. Base Usage Penalty: Non-linear penalty for congested bases
        base_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not tug_states[k_id]['in_use']:
                b_idx = abs(tug_states[k_id]['b_id']) - 1
                usage_ratio = base_usage[tug_states[k_id]['b_id']] / base_caps[b_idx]
                base_penalty += 4.0 * (usage_ratio ** 2)

        total_score = bottleneck_score + urgency_score + efficiency_score + match_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
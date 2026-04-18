from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Aware Heuristic (RBAH).
    
    Improves stability by normalizing scoring metrics across different instance scales
    and employing a more flexible coalition selection logic.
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

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Update travel and service metrics
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort uncompleted tasks by a mix of urgency and required HP to ensure diversity
    # Using a combined rank to avoid fixed-window bias
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1] / horizon) + (1.0 / (task_hp_req[x-1] + 1)))
    search_scope = uncompleted[:20]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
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
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'total_f': f_travel + f_service + f_return,
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })

        if not feasible_pool: continue

        # Resource Slack Index (Total HP available / HP required)
        total_avail_hp = sum(f['hp'] for f in feasible_pool)
        rsi = total_avail_hp / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 5.0
        
        # Build coalition greedily based on efficiency (Fuel per HP)
        feasible_pool.sort(key=lambda x: x['total_f'] / (x['hp'] + 0.1))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        sum_slack = 0.0
        total_coalition_fuel = 0.0
        
        for f_tug in feasible_pool:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(f_tug['id'])
            current_hp += f_tug['hp']
            max_arr = max(max_arr, f_tug['arr'])
            sum_slack += f_tug['slack']
            total_coalition_fuel += f_tug['total_f']
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp >= task_hp_req[t_idx]:
            sync_start = max(max_arr, task_tw_lower[t_idx])
            
            # Scoring Components (Normalized 0-1)
            # 1. Bottleneck: High if RSI is low
            bottleneck_score = 1.0 / (rsi + 0.5)
            # 2. Urgency: High if task_tw_upper is close
            urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
            # 3. Temporal Slack: High if tugs stay flexible
            avg_slack_score = (sum_slack / len(selected_tugs)) / horizon
            # 4. Efficiency: Normalized by fuel capacity to stay scale-invariant
            efficiency_score = 1.0 - (total_coalition_fuel / (sum(tug_fuel_cap[i] for i in selected_tugs) + 1))
            
            # Base Balance Penalty (Non-linear to penalize near-empty bases)
            base_penalty = 0.0
            for t_id in selected_tugs:
                if len(routes[t_id]) == 0:
                    b_idx = tug_states[t_id]['b_idx']
                    usage_ratio = base_usage[b_idx] / base_caps[b_idx]
                    base_penalty += (usage_ratio ** 2) * 0.5

            # Weighted sum for final score
            score = (10.0 * bottleneck_score) + (6.0 * urgency_score) + (2.0 * avg_slack_score) + (1.5 * efficiency_score) - base_penalty
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=tid,
                    start_time=sync_start
                )

    return best_op, {}
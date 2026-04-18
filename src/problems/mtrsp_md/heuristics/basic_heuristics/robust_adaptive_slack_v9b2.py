from src.problems.mtrsp_md.components import *
import math

def robust_adaptive_slack_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Adaptive Slack-Aware Heuristic (RASA).
    
    Improvements:
    - Normalized multi-objective scoring to handle instance scale variance.
    - Dynamic search window for uncompleted tasks.
    - Greedy coalition building to improve feasibility in high-demand scenarios.
    - Nonlinear base capacity penalties.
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
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Accumulate fuel and track end time/location
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort by urgency and dynamic search window
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    search_limit = max(10, int(len(uncompleted) * 0.3))
    search_scope = uncompleted[:search_limit]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'slack': horizon - (early_start + task_durations[t_idx] + ret_time),
                'b_id': tug['b_id']
            })
            total_available_hp += tug['hp']

        if not feasible_pool or total_available_hp < task_hp_req[t_idx]:
            continue

        # 4b. Greedy Coalition Selection
        # Sort by arrival time primarily to maximize temporal flexibility
        feasible_pool.sort(key=lambda x: (x['arr'], x['cost'] / (x['hp'] + 1e-6)))
        
        selected_tugs = []
        current_hp = 0.0
        for p_tug in feasible_pool:
            selected_tugs.append(p_tug)
            current_hp += p_tug['hp']
            if current_hp >= task_hp_req[t_idx] or len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx]: continue

        # 4c. Calculate Coalition Metrics
        sync_start = max(max(t['arr'] for t in selected_tugs), task_tw_lower[t_idx])
        total_coalition_cost = sum(t['cost'] for t in selected_tugs)
        avg_slack = sum(t['slack'] for t in selected_tugs) / len(selected_tugs)
        
        # 4d. Normalizing and Scoring
        # Resource Scarcity (RSI)
        rsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        rsi_score = 1.0 / (1.0 + rsi) # 0 to 1, higher is more critical
        
        # Urgency
        urgency_score = 1.0 - (task_tw_upper[t_idx] / horizon)
        
        # Relative Cost (normalized by HP)
        efficiency_score = 1.0 / (1.0 + (total_coalition_cost / max(1.0, current_hp)))
        
        # Time Slack
        slack_score = avg_slack / horizon
        
        # Base Penalty (Non-linear)
        base_penalty = 0.0
        for t_data in selected_tugs:
            if not tug_states[t_data['id']]['in_use']:
                usage_ratio = base_usage[t_data['b_id']] / base_caps[abs(t_data['b_id'])-1]
                base_penalty += 0.5 * (usage_ratio ** 2)

        # Weighted Score
        score = (10.0 * rsi_score) + (6.0 * urgency_score) + (3.0 * slack_score) + (2.0 * efficiency_score) - base_penalty
        
        if score > max_global_score:
            max_global_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
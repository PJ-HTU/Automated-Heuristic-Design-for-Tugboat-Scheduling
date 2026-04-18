from src.problems.mtrsp_md.components import *
import math

def adaptive_scarcity_aware_v3n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved Heuristic: Adaptive Scarcity-Aware Multi-Objective (ASAMO).
    
    Refinements:
    - Normalizes scores to handle instance scale variance.
    - Calculates scarcity based on reachable windows rather than total HP.
    - Implements a more robust fuel-efficiency check for collaborative tasks.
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
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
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
    
    # Sort by urgency for a prioritized search
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_scope = uncompleted[:20] 
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        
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
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'eff': (f_travel + f_service) / tug['hp'],
                'slack': horizon - (start_time + task_durations[t_idx] + time_matrix[ret_key])
            })

        if not feasible_pool: continue

        # Scarcity Metric: How many tugs can reach this task vs how many are needed
        scarcity = 1.0 / (len(feasible_pool) + 0.1)
        
        # Build Coalition: Greedy by efficiency
        feasible_pool.sort(key=lambda x: x['eff'])
        current_hp = 0.0
        selected_tugs = []
        
        for p_tug in feasible_pool:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(p_tug)
            current_hp += p_tug['hp']
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Calculate Coalition Stats
        sync_start = max(max(t['arr'] for t in selected_tugs), task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx]: continue
        
        total_coalition_cost = sum(t['cost'] for t in selected_tugs)
        avg_vessel_slack = sum(t['slack'] for t in selected_tugs) / len(selected_tugs)
        
        # --- Normalized Scoring (0.0 to 1.0 for each component) ---
        # 1. Scarcity (Higher is better)
        s_score = scarcity 
        # 2. Urgency (Closer to deadline is higher)
        u_score = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon if horizon > 0 else 0
        # 3. Slack (Higher remaining time is better)
        sl_score = avg_vessel_slack / horizon
        # 4. Fuel Penalty (Normalized by a large constant or estimated max)
        f_penalty = total_coalition_cost / 1000.0
        
        # Base Balance Penalty: avoid over-relying on one base early
        b_penalty = 0.0
        for st in selected_tugs:
            if not tug_states[st['id']]['in_use']:
                b_penalty += (base_usage[tug_states[st['id']]['b_id']] / base_caps[abs(tug_states[st['id']]['b_id'])-1])

        # Composite Score
        score = (10.0 * s_score) + (6.0 * u_score) + (2.0 * sl_score) - (0.1 * f_penalty) - (0.5 * b_penalty)
        
        if score > max_global_score:
            max_global_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
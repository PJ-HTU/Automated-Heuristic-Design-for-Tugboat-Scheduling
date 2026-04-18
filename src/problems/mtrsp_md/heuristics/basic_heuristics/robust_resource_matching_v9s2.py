from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_resource_matching_v9s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching (RRM).
    
    Improves stability by normalizing multi-objective scores and using an adaptive 
    search scope. It balances bottleneck task prioritization with geographic 
    accessibility and base capacity conservation.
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
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel + Service
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'in_motion': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    candidates = []
    
    # Adaptive search scope: wider when more tasks are left
    scope_size = max(15, int(len(uncompleted) * 0.4))
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_scope = uncompleted[:scope_size]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_motion'] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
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
                'cost': f_travel + f_service, 'in_motion': tug['in_motion'],
                'b_idx': tug['b_idx']
            })
            total_available_hp += tug['hp']

        if not feasible_pool or total_available_hp < task_hp_req[t_idx]:
            continue

        # Resource Scarcity Index (RSI)
        rsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        
        # Build Coalition: Prefer in-motion tugs first, then efficient ones
        feasible_pool.sort(key=lambda x: (not x['in_motion'], x['cost'] / (x['hp'] + 1e-6)))
        
        best_coalition = None
        current_hp = 0.0
        selected_tugs = []
        
        for tug_info in feasible_pool:
            selected_tugs.append(tug_info)
            current_hp += tug_info['hp']
            if current_hp >= task_hp_req[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        if current_hp >= task_hp_req[t_idx]:
            sync_start = max(max(t['arr'] for t in selected_tugs), task_tw_lower[t_idx])
            if sync_start <= task_tw_upper[t_idx]:
                c_cost = sum(t['cost'] for t in selected_tugs)
                # Base load penalty for the coalition
                b_penalty = sum(1.0 for t in selected_tugs if not t['in_motion'])
                
                candidates.append({
                    'tid': tid,
                    'tugs': [t['id'] for t in selected_tugs],
                    'start_time': sync_start,
                    'rsi': rsi,
                    'cost': c_cost,
                    'urgency': (horizon - task_tw_upper[t_idx]) / horizon,
                    'b_penalty': b_penalty
                })

    if not candidates:
        return None, {}

    # 5. Robust Scoring with Normalization
    # We find max values for normalization to keep scores stable across instances
    max_cost = max(c['cost'] for c in candidates) + 1.0
    min_rsi = min(c['rsi'] for c in candidates)
    
    best_op = None
    max_total_score = -float('inf')
    
    for c in candidates:
        # Bottleneck: 1/RSI (Normalized roughly by min_rsi)
        s_bottleneck = min_rsi / (c['rsi'] + 1e-6)
        # Efficiency: Inverse of cost
        s_efficiency = 1.0 - (c['cost'] / max_cost)
        # Urgency: Already 0-1
        s_urgency = c['urgency']
        
        # Weighted Score
        total_score = (7.0 * s_bottleneck) + (5.0 * s_urgency) + (3.0 * s_efficiency) - (1.5 * c['b_penalty'])
        
        if total_score > max_total_score:
            max_total_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=c['tugs'],
                task_id=c['tid'],
                start_time=c['start_time']
            )

    return best_op, {}
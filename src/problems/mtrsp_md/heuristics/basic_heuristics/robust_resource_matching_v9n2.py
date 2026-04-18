from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_resource_matching_v9n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching (RRM) Heuristic.
    
    Improves stability by using normalized scoring metrics, accounting for idle time,
    and dynamically evaluating bottleneck resources across different instance scales.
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
    avg_fuel_rate = sum(tug_hp[k] * (tug_alphas[k] + tug_betas[k]) / 2 for k in range(num_tugboats)) / num_tugboats
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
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
    
    # Sort uncompleted tasks by urgency and requirement complexity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    search_scope = uncompleted[:min(len(uncompleted), 25)]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for first departure
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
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
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service,
                'idle': max(0, task_tw_lower[t_idx] - arr_time),
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })
            total_available_hp += tug['hp']

        if not feasible_pool: continue

        # Bottleneck metrics
        rsi = total_available_hp / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 5.0
        
        # Sort by efficiency and temporal fit
        feasible_pool.sort(key=lambda x: (x['cost'] / x['hp']) + x['idle'])
        
        best_coalition = None
        min_coalition_cost = float('inf')
        
        # Limit combinations to maintain performance while keeping quality
        pool_limit = 12
        for r in range(1, min(len(feasible_pool), task_max_vessels[t_idx]) + 1):
            found_r = False
            for combo in combinations(feasible_pool[:pool_limit], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return horizon for all
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_states[c['id']]['b_id'])}"] > horizon for c in combo):
                    continue
                
                c_cost = sum(c['cost'] for c in combo)
                c_idle = sum(max(0, sync_start - c['arr']) for c in combo)
                
                # Composite cost including idle time penalty
                effective_cost = c_cost + (c_idle * avg_fuel_rate)
                
                if effective_cost < min_coalition_cost:
                    min_coalition_cost = effective_cost
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'avg_slack': sum(c['slack'] for c in combo)/r,
                        'total_cost': c_cost
                    }
                    found_r = True
            if found_r: break # Heuristic: if we found a good coalition of size r, r+1 is likely less efficient

        if best_coalition:
            # Scoring components (Normalized to [0, 1] where possible)
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            slack_score = best_coalition['avg_slack'] / horizon
            bottleneck_score = 1.0 / (rsi + 0.5)
            
            # Normalized cost (compared to an average task's expected fuel)
            norm_cost = best_coalition['total_cost'] / (avg_fuel_rate * 1.0 + 1e-6)
            
            # Base Balance
            base_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if len(routes[t_id]) == 0:
                    b_idx = tug_states[t_id]['b_idx']
                    base_penalty += (base_usage[b_idx] / base_caps[b_idx])

            # Final scoring weights
            score = (10.0 * bottleneck_score) + (6.0 * urgency) + (3.0 * slack_score) - (0.5 * norm_cost) - (2.0 * base_penalty)
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
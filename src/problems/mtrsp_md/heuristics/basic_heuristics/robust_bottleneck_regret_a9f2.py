from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_regret_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck & Regret-Aware Heuristic (RBRA).
    
    This version improves stability by:
    1. Normalizing scoring components to handle various instance scales.
    2. Incorporating a 'Regret' logic for temporal windows.
    3. Balancing base utilization and tugboat reuse.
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
    base_usage = {b_id: 0 for b_id in range(-num_state['num_bases'], 0)}
    # Correction: bases are -1, -2...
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

    best_op = None
    max_global_score = -float('inf')
    
    # Expand search scope for stability across larger instances
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_scope = uncompleted[:25] 
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: only applies if tugboat is currently at base
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = str(num_tasks + abs(tug['b_id']))
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'in_use': tug['in_use'],
                'tightness': (task_tw_upper[t_idx] - start_time) / (horizon + 1e-6)
            })

        if not feasible_pool: continue

        # Resource Scarcity Factor (Bottleneck)
        total_hp = sum(p['hp'] for p in feasible_pool)
        if total_hp < task_hp_req[t_idx]: continue
        
        rsi = total_hp / (task_hp_req[t_idx] + 1.0)
        
        # Build Coalition: Prioritize tugs already in use to save base capacity
        feasible_pool.sort(key=lambda x: (not x['in_use'], x['cost'] / x['hp']))
        
        best_coalition = None
        # Check combinations within a reasonably sized efficient subset
        subset = feasible_pool[:8]
        for r in range(1, min(len(subset), task_max_vessels[t_idx]) + 1):
            for combo in combinations(subset, r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify return path for all
                valid_combo = True
                total_c = 0
                for c in combo:
                    ret_time = time_matrix.get(f"{tid}_{num_tasks + abs(tug_bases[c['id']])}", 0)
                    if sync_start + task_durations[t_idx] + ret_time > horizon:
                        valid_combo = False; break
                    total_c += c['cost']
                
                if valid_combo:
                    if best_coalition is None or total_c < best_coalition['total_cost']:
                        best_coalition = {
                            'tugs': [c['id'] for c in combo], 
                            'start': sync_start, 
                            'total_cost': total_c,
                            'avg_tightness': sum(c['tightness'] for c in combo) / r
                        }

        if best_coalition:
            # Multi-objective scoring with normalization
            # 1. Bottleneck: Inverse of available HP relative to requirement
            # 2. Urgency: Remaining window for the task
            # 3. Efficiency: Cost relative to average HP
            # 4. Continuity: Bonus for using tugs already in the field
            
            urgency_score = 1.0 - (task_tw_upper[t_idx] - task_tw_lower[t_idx]) / horizon
            bottleneck_score = 1.0 / (rsi + 0.5)
            efficiency_score = 1.0 / (1.0 + (best_coalition['total_cost'] / (total_hp + 1.0)) * 0.01)
            
            # Weighted sum
            score = (10.0 * bottleneck_score) + (6.0 * urgency_score) + (4.0 * efficiency_score) + (2.0 * best_coalition['avg_tightness'])
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
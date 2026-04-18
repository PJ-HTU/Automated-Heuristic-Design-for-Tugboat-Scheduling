from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_coalition_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Coalition Heuristic (RBC).
    
    Improves stability by using normalized scoring, better resource matching,
    and a wider search scope to prevent local optima traps in diverse port layouts.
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    best_op = None
    max_task_priority = -float('inf')
    
    # Increase search scope to improve stability across instances
    # Sort by urgency and minimum required HP to find critical tasks
    search_scope = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))[:25]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        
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
            
            # Return path feasibility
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
            
            # Efficiency metrics
            efficiency = (f_travel + f_service) / (tug['hp'] * (time_matrix[travel_key] + task_durations[t_idx]))
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'eff': efficiency,
                'slack': task_tw_upper[t_idx] - start_time
            })

        if not feasible_pool: continue

        # Sort pool by a mix of HP fit and efficiency to avoid wasting high-HP tugs
        # We prefer tugs that are "just right" for the task's HP requirement
        feasible_pool.sort(key=lambda x: (x['eff'], -x['hp']))
        
        best_coalition = None
        min_coalition_metric = float('inf')
        
        # Greedy coalition building for the specific task
        for r in range(1, min(len(feasible_pool), task_max_vessels[t_idx]) + 1):
            # Check combinations of the best candidates
            for combo in combinations(feasible_pool[:8], r):
                current_hp = sum(c['hp'] for c in combo)
                if current_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify horizon for all
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_states[c['id']]['b_id'])}"] > horizon for c in combo):
                    continue
                
                # Coalition metric: weighted cost + HP waste penalty
                hp_waste = current_hp - task_hp_req[t_idx]
                total_cost = sum(c['cost'] for c in combo)
                metric = total_cost * (1.0 + 0.05 * hp_waste / (task_hp_req[t_idx] + 1))
                
                if metric < min_coalition_metric:
                    min_coalition_metric = metric
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'hp': current_hp,
                        'avg_eff': sum(c['eff'] for c in combo)/r
                    }

        if best_coalition:
            # Task Scoring for Selection (Robust Weights)
            # 1. Temporal Urgency (0-1)
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            # 2. Resource Scarcity (RSI)
            total_feasible_hp = sum(f['hp'] for f in feasible_pool)
            rsi = total_feasible_hp / (task_hp_req[t_idx] + 1e-6)
            scarcity = 1.0 / (rsi + 0.5)
            # 3. Efficiency
            fuel_norm = min_coalition_metric / (1000.0 * r) # Heuristic normalization
            
            # Base Balance
            balance_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if not routes[t_id]:
                    b_idx = tug_states[t_id]['b_idx']
                    balance_penalty += (base_usage[b_idx] + 1) / base_caps[b_idx]

            # Final Score
            task_score = (10.0 * scarcity) + (7.0 * urgency) - (0.1 * fuel_norm) - (0.5 * balance_penalty)
            
            if task_score > max_task_priority:
                max_task_priority = task_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
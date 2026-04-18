from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_matching_v2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Matching (RBM) Heuristic.
    
    This version improves stability by:
    1. Normalizing scoring components to be instance-agnostic.
    2. Using an adaptive search scope based on the number of uncompleted tasks.
    3. Incorporating a 'Base Scarcity' factor to prevent premature depletion of tugboats at critical bases.
    4. Refining coalition selection to prioritize feasibility and temporal alignment over raw efficiency.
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
                # Travel + Service
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Adaptive Search Scope
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    # Search more tasks if the problem is large to find better spatial clusters
    scope_size = max(10, min(len(uncompleted), int(num_tasks * 0.2)))
    search_scope = uncompleted[:scope_size]
    
    best_op = None
    max_global_score = -float('inf')
    
    for tid in search_scope:
        t_idx = tid - 1
        
        # 4a. Identify Feasible Tugs for this Task
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new deployments
            if not tug['in_use'] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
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
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'waiting': max(0, task_tw_lower[t_idx] - arr_time),
                'b_idx': tug['b_idx'], 'in_use': tug['in_use']
            })
            total_available_hp += tug['hp']

        if not feasible_pool or total_available_hp < task_hp_req[t_idx]:
            continue

        # 4b. Resource Scarcity Features
        rsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        urgency = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) / horizon
        
        # 4c. Coalition Building logic
        # Sort by a combination of cost efficiency and temporal fit
        feasible_pool.sort(key=lambda x: (x['cost'] / x['hp']) + (x['waiting'] * 0.5))
        
        best_coalition = None
        min_coalition_metric = float('inf')
        
        # Try different coalition sizes
        max_v = min(len(feasible_pool), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Check a limited set of the best candidates to maintain speed and stability
            for combo in combinations(feasible_pool[:min(len(feasible_pool), 8)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify all can return home after sync_start
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks + abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                # Metric: Fuel cost + penalty for using idle tugs from crowded bases
                c_cost = sum(c['cost'] for c in combo)
                base_impact = sum(1.0 for c in combo if not c['in_use'])
                
                if c_cost + (base_impact * 10.0) < min_coalition_metric:
                    min_coalition_metric = c_cost + (base_impact * 10.0)
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start,
                        'total_cost': c_cost,
                        'avg_waiting': sum(c['waiting'] for c in combo) / r
                    }

        if best_coalition:
            # 4d. Scoring Logic (Normalized for Stability)
            # Bottleneck: Inverse of RSI (max 10)
            bottleneck_score = 10.0 / (rsi + 0.5)
            # Urgency: Tasks closer to deadline get higher scores
            urgency_score = 5.0 * (1.0 - (task_tw_upper[t_idx] / horizon))
            # Efficiency: Lower cost relative to HP is better
            efficiency_score = 2.0 / (1.0 + (best_coalition['total_cost'] / (task_hp_req[t_idx] + 1)))
            
            # Base Balance: Penalize taking the last tugboats from a base
            scarcity_penalty = 0.0
            for t_id in best_coalition['tugs']:
                b_idx = tug_states[t_id]['b_idx']
                if not tug_states[t_id]['in_use']:
                    scarcity_penalty += (base_usage[b_idx] + 1) / base_caps[b_idx]

            final_score = bottleneck_score + urgency_score + efficiency_score - scarcity_penalty
            
            if final_score > max_global_score:
                max_global_score = final_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
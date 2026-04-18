from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_adaptive_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Adaptive Heuristic (RBA).
    
    This version improves stability by:
    1. Using dynamic normalization for scoring components.
    2. Implementing a more robust coalition selection that balances fuel and temporal displacement.
    3. Accounting for base-specific resource scarcity.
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
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'num_tasks': len(routes[k])
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort by a mix of deadline and central location to increase stability
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    # Wider search scope than original for stability across sparse/dense instances
    search_scope = uncompleted[:25] 
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if tug['num_tasks'] == 0:
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id']) - 1]:
                    continue
            
            # Reachability
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path
            dest_node = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            
            ret_time = time_matrix[rk]
            work_end = start_time + task_durations[t_idx]
            if work_end + ret_time > horizon: continue
            
            # Fuel
            f_travel = time_matrix[tk] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'ret_time': ret_time,
                'displacement': start_time - tug['time']
            })
            total_available_hp += tug['hp']

        if not feasible_pool or total_available_hp < task_hp_req[t_idx]:
            continue

        # Resource Scarcity Index (RSI)
        rsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        
        # Coalition Selection: Balance efficiency and temporal displacement
        # We sort by a weighted combination to avoid choosing a massive tug for a small task
        feasible_pool.sort(key=lambda x: (x['cost'] / x['hp']) * 0.7 + (x['displacement'] * 0.3))
        
        best_coalition = None
        min_coalition_metric = float('inf')
        
        # Check subsets of feasible tugs
        max_v = min(len(feasible_pool), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Limit combinations to maintain speed and stability
            for combo in combinations(feasible_pool[:8], r):
                current_hp = sum(c['hp'] for c in combo)
                if current_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify return for all
                if any(sync_start + task_durations[t_idx] + c['ret_time'] > horizon for c in combo):
                    continue
                
                # Metric: Total fuel + penalty for over-powering
                fuel_cost = sum(c['cost'] for c in combo)
                hp_waste = current_hp - task_hp_req[t_idx]
                metric = fuel_cost + (hp_waste * 0.1) 
                
                if metric < min_coalition_metric:
                    min_coalition_metric = metric
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'hp_ratio': current_hp / (task_hp_req[t_idx] + 1e-6)
                    }

        if best_coalition:
            # Multi-objective scoring with normalization
            urgency = (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 1e-6) / horizon
            bottleneck = 1.0 / (rsi + 0.5)
            
            # Base Balance: Higher penalty if base is near capacity
            base_scarcity_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if tug_states[t_id]['num_tasks'] == 0:
                    b_id = tug_states[t_id]['b_id']
                    usage_ratio = base_usage[b_id] / base_caps[abs(b_id) - 1]
                    base_scarcity_penalty += (usage_ratio ** 2) * 2.0

            # Composite Score
            # Weight bottlenecking highest to ensure hard tasks are handled early
            score = (15.0 * bottleneck) + (10.0 / (urgency + 0.1)) - (0.0002 * min_coalition_metric) - base_scarcity_penalty
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
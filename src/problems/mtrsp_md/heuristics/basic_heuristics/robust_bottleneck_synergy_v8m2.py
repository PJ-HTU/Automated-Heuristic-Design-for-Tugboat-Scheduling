from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_synergy_v8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Synergy (RBS) Heuristic.
    
    Improves stability by normalizing scoring components and using a more holistic 
    evaluation of tugboat-task synergy, accounting for both fuel and temporal impact.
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
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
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
    
    # Consider more tasks to avoid getting stuck in local minima
    search_scope = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])[:25]
    
    # Global normalization factors (approximate)
    avg_fuel_per_task = sum(tug_alphas) / num_tugboats * sum(tug_hp) / num_tugboats * (sum(task_durations) / num_tasks)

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
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            finish_time = start_time + task_durations[t_idx]
            if finish_time + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            # Efficiency metric: fuel per HP provided, penalty for waiting or long travel
            efficiency = (f_travel + f_service) / tug['hp']
            temporal_cost = (start_time - tug['time']) # Time consumed
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'eff': efficiency,
                'temp_cost': temporal_cost,
                'slack': horizon - (finish_time + ret_time)
            })

        if not feasible_pool: continue

        # Resource Scarcity Index (RSI)
        total_avail_hp = sum(f['hp'] for f in feasible_pool)
        rsi = total_avail_hp / (task_hp_req[t_idx] + 1e-6)
        
        # Sort by a blend of efficiency and temporal impact
        feasible_pool.sort(key=lambda x: (x['eff'] * 0.7 + x['temp_cost'] * 0.3))
        
        best_coalition = None
        min_coalition_val = float('inf')
        
        # Collaborative search
        max_v = min(len(feasible_pool), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Use smaller combo window for speed but higher quality candidates
            for combo in combinations(feasible_pool[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Double check horizon for all
                valid_horizon = True
                for c in combo:
                    dest_node = num_tasks + abs(tug_states[c['id']]['b_id'])
                    if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                        valid_horizon = False
                        break
                if not valid_horizon: continue
                
                c_fuel_cost = sum(c['cost'] for c in combo)
                # Weighted objective for coalition: fuel + start_time delay
                c_val = c_fuel_cost + (sync_start * 10.0) 
                
                if c_val < min_coalition_val:
                    min_coalition_val = c_val
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'avg_slack': sum(c['slack'] for c in combo)/r,
                        'fuel': c_fuel_cost
                    }

        if best_coalition:
            # Scoring Components (Normalized 0-1 where possible)
            # 1. Bottleneck: Inverse RSI
            bottleneck_score = 1.0 / (rsi + 0.5)
            # 2. Urgency: How close to the deadline
            urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
            # 3. Temporal Slack: How much time is left for the tugs
            slack_score = best_coalition['avg_slack'] / horizon
            # 4. Fuel Efficiency: Relative to average
            fuel_penalty = best_coalition['fuel'] / (avg_fuel_per_task * 2.0 + 1e-6)
            
            # 5. Base Balance: Avoid draining a base too early
            base_balance_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if not routes[t_id]:
                    b_idx = tug_states[t_id]['b_idx']
                    base_balance_penalty += (base_usage[b_idx] / base_caps[b_idx])

            total_score = (10.0 * bottleneck_score) + (6.0 * urgency_score) + \
                          (2.0 * slack_score) - (1.5 * fuel_penalty) - (1.0 * base_balance_penalty)
            
            if total_score > max_global_score:
                max_global_score = total_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
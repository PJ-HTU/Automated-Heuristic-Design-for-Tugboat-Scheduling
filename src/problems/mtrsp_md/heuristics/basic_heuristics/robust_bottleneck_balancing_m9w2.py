from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_balancing_m9w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Balancing (RBB) Heuristic.
    
    Improves stability by using adaptive search windows, normalized bottleneck scoring,
    and a multi-criteria coalition selection that balances arrival time with fuel efficiency.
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Adaptive search scope: at least 10 or 20% of uncompleted tasks
    scope_size = max(10, int(len(uncompleted) * 0.3))
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))
    search_scope = uncompleted[:scope_size]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time_limit = max(arr_time, task_tw_lower[t_idx])
            if start_time_limit > task_tw_upper[t_idx]: continue
            
            # Check return path for feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time_limit + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'fuel_margin': tug_fuel_cap[k] - (tug['fuel'] + f_travel + f_service + f_return)
            })
            total_available_hp += tug['hp']

        if not feasible_pool: continue

        # Resource Slack Index (RSI) - Bottleneck detection
        rsi = total_available_hp / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 5.0
        
        # Sort pool by a mix of arrival time (for feasibility) and cost (for efficiency)
        feasible_pool.sort(key=lambda x: (x['arr'], x['cost']/x['hp']))
        
        best_coalition = None
        min_coalition_impact = float('inf')
        
        # Try finding a valid coalition (limit combinations to keep it fast)
        max_r = min(len(feasible_pool), task_max_vessels[t_idx])
        found_coalition = False
        for r in range(1, max_r + 1):
            if found_coalition and r > 1: break # Heuristic: usually smaller coalitions are better for fuel
            
            # Use a smaller slice of pool for combinations to prevent explosion
            for combo in combinations(feasible_pool[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify return time for all in combo
                valid_combo = True
                for c in combo:
                    dest_node = num_tasks + abs(tug_states[c['id']]['b_id'])
                    if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                        valid_combo = False
                        break
                if not valid_combo: continue
                
                # Impact = total fuel + penalty for using up time slack
                total_f = sum(c['cost'] for c in combo)
                avg_fuel_margin = sum(c['fuel_margin'] for c in combo) / r
                impact = total_f - (0.1 * avg_fuel_margin)
                
                if impact < min_coalition_impact:
                    min_coalition_impact = impact
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start,
                        'avg_arr': sum(c['arr'] for c in combo)/r
                    }
                    found_coalition = True

        if best_coalition:
            # Normalized Scoring
            # 1. Bottleneck: High for tasks with low relative HP supply
            # 2. Urgency: How close are we to the deadline
            # 3. Time Efficiency: Distance between earliest arrival and start
            
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            bottleneck = 1.0 / (rsi + 0.5)
            wait_time = (best_coalition['start'] - best_coalition['avg_arr']) / horizon
            
            # Base balance
            base_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if len(routes[t_id]) == 0:
                    b_idx = tug_states[t_id]['b_idx']
                    base_penalty += (base_usage[b_idx] + 1) / base_caps[b_idx]

            score = (10.0 * bottleneck) + (6.0 * urgency) - (2.0 * wait_time) - (0.5 * base_penalty)
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
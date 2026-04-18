from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def adaptive_bottleneck_priority_v9t2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Bottleneck Priority (ABP) Heuristic.
    
    Improves stability by normalizing multi-objective scores and using an adaptive 
    coalition selection mechanism that balances temporal readiness with fuel efficiency.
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
    
    # Sort by urgency (Deadline)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    # Increased search scope for robustness
    search_scope = uncompleted[:min(25, len(uncompleted))]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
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
            
            # Merit score for tug selection: combines early arrival and fuel efficiency
            # Normalized arrival (0 = at lower bound, 1 = at upper bound)
            tw_span = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) or 1.0
            norm_arr = (start_time - task_tw_lower[t_idx]) / tw_span
            norm_fuel = (f_travel + f_service) / (tug_fuel_cap[k] or 1.0)
            
            merit = norm_arr * 0.6 + norm_fuel * 0.4
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'merit': merit,
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })
            total_available_hp += tug['hp']

        if not feasible_pool: continue

        # Resource Slack Index (RSI)
        rsi = total_available_hp / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 5.0
        
        # Adaptive Coalition Building: Sort by Merit (Arrival + Fuel)
        feasible_pool.sort(key=lambda x: x['merit'])
        
        best_coalition = None
        min_coalition_merit = float('inf')
        
        # Check combinations of top-tier tugs
        max_c_size = min(len(feasible_pool), task_max_vessels[t_idx])
        for r in range(1, max_c_size + 1):
            # Limit combinations to maintain speed while being robust
            pool_limit = 8 if r > 1 else 12 
            for combo in combinations(feasible_pool[:pool_limit], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify return leg for all
                valid_combo = True
                for c in combo:
                    ret_key = f"{tid}_{num_tasks + abs(tug_states[c['id']]['b_id'])}"
                    if sync_start + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                        valid_combo = False
                        break
                if not valid_combo: continue
                
                c_merit = sum(c['merit'] for c in combo) / r
                if c_merit < min_coalition_merit:
                    min_coalition_merit = c_merit
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'avg_slack': sum(c['slack'] for c in combo)/r,
                        'total_cost': sum(c['cost'] for c in combo)
                    }

        if best_coalition:
            # Multi-Objective Scoring with Robust Normalization
            # 1. Bottleneck (RSI): Higher score for tasks with few resources
            s_bottleneck = 1.0 / (rsi + 0.5)
            # 2. Urgency: How close is the deadline
            s_urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # 3. Temporal Slack: Remaining time for the tugboats
            s_slack = best_coalition['avg_slack'] / horizon
            # 4. Efficiency: Cost relative to average HP-hour cost
            s_efficiency = 1.0 / (1.0 + (best_coalition['total_cost'] / (task_hp_req[t_idx] or 1000.0)))
            
            # Base Balance
            base_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if len(routes[t_id]) == 0:
                    b_idx = tug_states[t_id]['b_idx']
                    base_penalty += (base_usage[b_idx] / base_caps[b_idx]) * 0.2

            # Weighted sum for stability
            score = (10.0 * s_bottleneck) + (6.0 * s_urgency) + (3.0 * s_slack) + (2.0 * s_efficiency) - base_penalty
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
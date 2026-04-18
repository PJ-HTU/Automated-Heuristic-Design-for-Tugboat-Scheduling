from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_adaptive_m2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Adaptive Heuristic (RBA).
    
    Improves stability by using normalized scoring metrics and a more robust 
    coalition evaluation that balances resource scarcity, temporal urgency, 
    and total fuel impact (including return-to-home).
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k],
            'alpha': tug_alphas[k], 'beta': tug_betas[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort uncompleted tasks by normalized urgency
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    # Search window scales with problem size for stability
    search_limit = max(10, int(num_tasks * 0.2))
    search_scope = uncompleted[:search_limit]
    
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
            
            # Return path check (Origin Return)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Full fuel consumption including eventual return
            f_travel = time_matrix[travel_key] * tug['beta'] * tug['hp']
            f_service = task_durations[t_idx] * tug['alpha'] * tug['hp']
            f_return = ret_time * tug['beta'] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'total_cost': f_travel + f_service + f_return,
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time),
                'efficiency': (f_travel + f_service) / (tug['hp'] + 0.1)
            })

        if not feasible_pool: continue

        # Scarcity Metric: How many tugs can actually do this task?
        total_avail_hp = sum(f['hp'] for f in feasible_pool)
        if total_avail_hp < task_hp_req[t_idx]: continue
        
        rsi = task_hp_req[t_idx] / (total_avail_hp + 1.0) # Higher means more critical
        
        # Build coalition: prioritize efficiency but also temporal flexibility
        feasible_pool.sort(key=lambda x: x['efficiency'])
        
        best_coalition = None
        best_c_score = -float('inf')
        
        # Limit combinations to maintain speed
        potential_tugs = feasible_pool[:8]
        for r in range(1, min(len(potential_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(potential_tugs, r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check all tugs in combo for horizon
                valid_combo = True
                for c in combo:
                    dest_node = num_tasks + abs(tug_states[c['id']]['b_id'])
                    if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                        valid_combo = False
                        break
                if not valid_combo: continue
                
                # Internal coalition scoring
                total_cost = sum(c['total_cost'] for c in combo)
                avg_slack = sum(c['slack'] for c in combo) / r
                # Prefer coalitions that don't waste excess HP
                hp_waste = sum(c['hp'] for c in combo) - task_hp_req[t_idx]
                
                c_score = - (0.01 * total_cost) + (1.0 * avg_slack) - (0.05 * hp_waste)
                
                if c_score > best_c_score:
                    best_c_score = c_score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start, 'avg_slack': avg_slack, 'cost': total_cost}

        if best_coalition:
            # Global Task Selection Scoring
            # Normalize components to [0, 1] range for stability
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            slack_norm = best_coalition['avg_slack'] / horizon
            
            # Final scoring weights
            score = (10.0 * rsi) + (5.0 * urgency) + (2.0 * slack_norm) - (0.0001 * best_coalition['cost'])
            
            # Penalty for using restricted base capacity early
            for t_id in best_coalition['tugs']:
                if len(routes[t_id]) == 0:
                    b_idx = tug_states[t_id]['b_idx']
                    score -= (base_usage[b_idx] / base_caps[b_idx]) * 2.0

            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
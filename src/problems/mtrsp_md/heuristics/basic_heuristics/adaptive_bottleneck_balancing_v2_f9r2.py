from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def adaptive_bottleneck_balancing_v2_f9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Bottleneck Balancing (ABB).
    
    This heuristic improves stability by using normalized scoring metrics and 
    a more robust bottleneck detection mechanism that accounts for both 
    temporal constraints and resource (HP) scarcity.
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
                # Travel + Service
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Sort uncompleted tasks by a mix of urgency and HP requirement
    # This prevents ignoring high-HP tasks until it's too late
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    search_scope = uncompleted[:20] # Slightly wider scope for stability
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if not started, check if base has room
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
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
                'fuel_inc': f_travel + f_service,
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })

        if not feasible_pool: continue

        # Bottleneck metrics
        total_hp_available = sum(p['hp'] for p in feasible_pool)
        if total_hp_available < task_hp_req[t_idx]: continue
        
        # Resource Scarcity Index (Lower is more critical)
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Coalition Selection: Greedy but prioritize preserving high-HP tugs if possible
        # Sort by efficiency (fuel per HP-hour)
        feasible_pool.sort(key=lambda x: (x['fuel_inc'] / (x['hp'] * task_durations[t_idx] + 1e-6)))
        
        best_coalition = None
        min_coalition_cost = float('inf')
        
        # Try to find a valid coalition
        for r in range(1, min(len(feasible_pool), task_max_vessels[t_idx]) + 1):
            # Check combinations from a reasonably efficient pool
            for combo in combinations(feasible_pool[:8], r):
                current_hp = sum(c['hp'] for c in combo)
                if current_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check all return constraints again with sync_start
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_states[c['id']]['b_id'])}"] > horizon for c in combo):
                    continue
                
                total_fuel = sum(c['fuel_inc'] for c in combo)
                if total_fuel < min_coalition_cost:
                    min_coalition_cost = total_fuel
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'avg_slack': sum(c['slack'] for c in combo) / r
                    }
            if best_coalition: break # Found a good one for this tid

        if best_coalition:
            # Normalized Scoring
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            hp_criticality = 1.0 / (rsi + 0.5)
            efficiency = 1.0 / (1.0 + (min_coalition_cost / 500.0)) # Normalize cost
            slack_val = best_coalition['avg_slack'] / horizon
            
            # Base Balance
            base_impact = 0.0
            for t_id in best_coalition['tugs']:
                if not routes[t_id]:
                    b_id = tug_states[t_id]['b_id']
                    base_impact += (base_usage[b_id] / base_caps[abs(b_id)-1])

            # Final Score Weights (tuned for stability)
            score = (10.0 * hp_criticality) + (7.0 * urgency) + (3.0 * efficiency) + (2.0 * slack_val) - (1.5 * base_impact)
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
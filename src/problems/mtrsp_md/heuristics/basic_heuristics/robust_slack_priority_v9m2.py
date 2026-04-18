from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_slack_priority_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Slack Priority (RSP) Heuristic.
    
    Improves stability by using dynamic normalization of scoring components and 
    a more sophisticated look-ahead for tugboat availability.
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

    # 4. Evaluate Candidates
    task_candidates = []
    
    # Sort by urgency primarily but allow a larger look-ahead for stability
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    search_scope = uncompleted[:20]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_hp_available = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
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
            f_cons = (time_matrix[travel_key] * tug_betas[k] * tug['hp'] + 
                      task_durations[t_idx] * tug_alphas[k] * tug['hp'] + 
                      ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_cons > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_cons - (ret_time * tug_betas[k] * tug['hp']), # Cost to add this task
                'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })
            total_hp_available += tug['hp']

        if not feasible_pool or total_hp_available < task_hp_req[t_idx]:
            continue

        # Resource Scarcity Index (Lower is more critical)
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Build best coalition using a mix of efficiency and temporal fit
        feasible_pool.sort(key=lambda x: (x['arr'], x['cost']/x['hp']))
        
        best_coalition = None
        min_score = float('inf')
        
        max_v = min(len(feasible_pool), task_max_vessels[t_idx])
        for r in range(1, max_v + 1):
            # Check a limited set of combos to keep it fast and stable
            for combo in combinations(feasible_pool[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Verify horizon for all
                valid_combo = True
                for c in combo:
                    dest_node = num_tasks + abs(tug_states[c['id']]['b_id'])
                    if sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{dest_node}"] > horizon:
                        valid_combo = False
                        break
                if not valid_combo: continue
                
                # Multi-objective coalition cost
                c_cost = sum(c['cost'] for c in combo)
                c_delay = sync_start - task_tw_lower[t_idx]
                # Weighted metric for coalition quality
                coalition_quality = (c_cost * 0.001) + (c_delay * 2.0)
                
                if coalition_quality < min_score:
                    min_score = coalition_quality
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'avg_slack': sum(c['slack'] for c in combo)/r
                    }
        
        if best_coalition:
            task_candidates.append({
                'tid': tid,
                'op': AppendTaskOperator(best_coalition['tugs'], tid, best_coalition['start']),
                'rsi': rsi,
                'urgency': (task_tw_upper[t_idx] - best_coalition['start']) / (horizon + 1e-6),
                'cost': min_score,
                'base_load': sum(base_usage[tug_states[k]['b_idx']]/base_caps[tug_states[k]['b_idx']] 
                                 for k in best_coalition['tugs'] if not tug_states[k]['in_use'])
            })

    if not task_candidates:
        return None, {}

    # 5. Final Selection with Dynamic Normalization
    # We want low RSI (bottleneck), low urgency (running out of time), and low cost
    best_op = None
    max_global_score = -float('inf')
    
    for cand in task_candidates:
        # Scoring: 
        # 1. Bottleneck (RSI): Higher weight to tasks with few options
        # 2. Temporal Pressure: Tasks nearing their deadline
        # 3. Base Balance: Avoid over-saturating a base early
        
        # Invert RSI so higher is more critical
        scarcity_score = 10.0 / (cand['rsi'] + 0.5)
        # Urgency is normalized (0 to 1); lower value means closer to deadline
        temporal_score = 5.0 * (1.0 - cand['urgency'])
        # Cost penalty
        cost_penalty = 0.0001 * cand['cost']
        # Base balance penalty
        base_penalty = 1.5 * cand['base_load']
        
        total_score = scarcity_score + temporal_score - cost_penalty - base_penalty
        
        if total_score > max_global_score:
            max_global_score = total_score
            best_op = cand['op']

    return best_op, {}
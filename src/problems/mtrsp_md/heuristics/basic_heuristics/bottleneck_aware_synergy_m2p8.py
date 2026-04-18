from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def bottleneck_aware_synergy_m2p8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Bottleneck-Aware (STBA) Heuristic.
    
    Strategy:
    1. Bottleneck Identification: Calculates a 'Tightness Index' for each task based on 
       the ratio of HP demand to the total HP of feasible tugboats.
    2. Reachability Analysis: Identifies 'critical' tugboats for whom a specific task 
       is one of the few remaining feasible options.
    3. Dual-Phase Coalition: Prioritizes tugs that are locally optimal (dist) and 
       globally efficient (HP matching).
    """
    
    # 1. Data Extraction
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

    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 2. Pre-calculate Tugboat States and Base Usage
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_fuel, curr_time, curr_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                curr_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
        
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k], 'idle': not routes[k]
        })

    # 3. Global Reachability & Bottleneck Analysis
    task_feasibility_map = {tid: [] for tid in uncompleted}
    tug_options_count = [0] * num_tugboats
    
    for tid in uncompleted:
        t_idx = tid - 1
        for tug in tug_states:
            # Base capacity check
            if tug['idle'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            fuel_needed = (time_matrix[travel_key] * tug_betas[tug['id']] * tug['hp']) + \
                          (task_durations[t_idx] * tug_alphas[tug['id']] * tug['hp']) + \
                          (time_matrix[ret_key] * tug_betas[tug['id']] * tug['hp'])
            
            if tug['fuel'] + fuel_needed <= tug['cap'] and (start_time + task_durations[t_idx] + time_matrix[ret_key] <= horizon):
                task_feasibility_map[tid].append({
                    'id': tug['id'], 'start': start_time, 'fuel_inc': fuel_needed, 'hp': tug['hp']
                })
                tug_options_count[tug['id']] += 1

    # 4. Scoring Tasks and Coalitions
    candidates = []
    for tid in uncompleted:
        feasible = task_feasibility_map[tid]
        if not feasible: continue
        
        t_idx = tid - 1
        total_available_hp = sum(f['hp'] for f in feasible)
        if total_available_hp < task_hp_req[t_idx]: continue
        
        # Tightness Index: How many tugs can do this vs how many are needed
        # High index = fewer options relative to requirement
        tightness = task_hp_req[t_idx] / (total_available_hp + 1.0)
        
        # Sort tugs by a blend of efficiency and 'tug flexibility'
        # We want to use tugs that are already out or have few other options
        feasible.sort(key=lambda x: (x['start'], x['fuel_inc'] / (x['hp'] + 1.0)))
        
        # Build Coalition (Greedy approach with HP-matching)
        best_coalition = None
        for r in range(1, min(len(feasible), task_max_vessels[t_idx]) + 1):
            # Evaluate the first few combinations (heuristic pruning)
            for combo in combinations(feasible[:8], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                total_fuel = sum(c['fuel_inc'] for c in combo)
                hp_waste = total_hp - task_hp_req[t_idx]
                
                # Metric: Lower is better
                coalition_score = total_fuel + (hp_waste * 50.0) 
                
                if best_coalition is None or coalition_score < best_coalition['score']:
                    best_coalition = {
                        'tugs': [c['id'] for c in combo],
                        'start': sync_start,
                        'score': coalition_score,
                        'total_fuel': total_fuel
                    }
            if best_coalition: break # Found smallest feasible r

        if best_coalition:
            # Task priority: tight time windows + global bottleneck + efficient coalition
            urgency = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) / horizon
            global_priority = (1.0 - urgency) * 0.4 + tightness * 0.6
            candidates.append({
                'tid': tid, 
                'op': AppendTaskOperator(best_coalition['tugs'], tid, best_coalition['start']),
                'priority': global_priority / (best_coalition['total_fuel'] / 5000.0 + 1.0)
            })

    if not candidates:
        return None, {}

    # 5. Return the best candidate based on priority
    candidates.sort(key=lambda x: x['priority'], reverse=True)
    return candidates[0]['op'], {}
from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def resource_aware_temporal_synergy_k8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Resource-Aware Temporal-Window Synergy (RATWS) Heuristic.
    
    Focuses on:
    1. Temporal Overlap Density: Prioritizing tasks in congested time windows.
    2. Power Efficiency: Minimizing horsepower waste.
    3. Return-Path Fuel Safety: Ensuring tugboats can return to their specific base.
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

    # 2. Identify Uncompleted Tasks and Calculate Temporal Overlap Density
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    overlap_density = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check if time windows [a1, b1+dur] and [a2, b2+dur] overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                count += 1
        overlap_density[t1] = count

    # 3. Pre-calculate Tugboat Status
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks
    best_op = None
    max_score = -float('inf')

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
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
            f_needed = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_needed <= tug['cap'] and start_time + task_durations[t_idx] + ret_time <= horizon:
                feasible_tugs.append({
                    'id': k, 'start': start_time, 'cost': f_needed, 'hp': tug['hp'],
                    'fuel_left_ratio': 1.0 - (tug['fuel'] + f_needed) / tug['cap']
                })
        
        if not feasible_tugs: continue
        
        # Two-Phase Coalition Search
        feasible_tugs.sort(key=lambda x: (x['start'], x['cost']))
        best_coalition = None
        best_coalition_score = -float('inf')
        
        # Consider different sizes of coalitions
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            # Focus on combinations of the top 7 most timely tugs
            for combo in combinations(feasible_tugs[:7], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Metric: Efficiency and Resource Preservation
                total_cost = sum(c['cost'] for c in combo)
                hp_waste = total_hp - task_hp_req[t_idx]
                avg_fuel_safety = sum(c['fuel_left_ratio'] for c in combo) / r
                
                # Coalition Score: lower cost, lower waste, higher fuel safety
                c_score = -(total_cost * 0.005) - (hp_waste * 0.01) + (avg_fuel_safety * 5.0)
                
                if c_score > best_coalition_score:
                    best_coalition_score = c_score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}

        if best_coalition:
            # Global Task Selection Score
            # 1. Temporal Pressure (Density + Urgency)
            density_factor = overlap_density[tid] / (len(uncompleted) + 1)
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            
            # 2. Base Balance Penalty
            balance_penalty = 0.0
            for k in best_coalition['tugs']:
                if not routes[k]:
                    b_idx = abs(tug_bases[k]) - 1
                    balance_penalty += (base_usage[b_idx] / base_caps[b_idx])
            
            # Synthesize Final Score
            final_score = (15.0 * density_factor) + (10.0 * urgency) + best_coalition_score - (3.0 * balance_penalty)
            
            if final_score > max_score:
                max_score = final_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
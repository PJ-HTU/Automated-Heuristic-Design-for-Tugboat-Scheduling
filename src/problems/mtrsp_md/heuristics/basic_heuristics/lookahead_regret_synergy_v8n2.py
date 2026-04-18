from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def lookahead_regret_synergy_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Lookahead Regret and Synergy Heuristic (LRS) - Version v8n2
    
    This heuristic focuses on:
    1. Regret-based task selection (difference between best and second-best start times).
    2. Spatial synergy: prioritizing tugboats that end up near other pending tasks.
    3. Horizon-aware feasibility pressure.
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

    # 3. Pre-calculate Tugboat and Base Status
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Task Candidates with Regret and Synergy
    task_proposals = []
    
    # Heuristic: Only look at the most urgent tasks for regret calculation to save time
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    eval_tasks = uncompleted[:min(len(uncompleted), 15)]

    for tid in eval_tasks:
        t_idx = tid - 1
        feasible_coalitions = []
        
        # Find all feasible tugs for this task
        candidate_tugs = []
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Fuel and Return check
            ret_key = f"{tid}_{num_tasks + abs(tug['b_id'])}"
            if ret_key not in time_matrix: continue
            ret_time = time_matrix[ret_key]
            
            f_needed = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_needed > tug['fuel_cap'] or start_time + task_durations[t_idx] + ret_time > horizon:
                continue
            
            candidate_tugs.append({'id': k, 'arr': arr_time, 'hp': tug['hp']})

        if not candidate_tugs:
            continue

        # Build coalitions for this task
        candidate_tugs.sort(key=lambda x: x['arr'])
        max_r = min(len(candidate_tugs), task_max_vessels[t_idx])
        
        for r in range(1, max_r + 1):
            # Pruned combination search
            for combo in combinations(candidate_tugs[:min(len(candidate_tugs), 6)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Synergy Score: How close is the exit of this task to other uncompleted tasks?
                exit_node = str(tid)
                spatial_synergy = 0
                for other_tid in uncompleted:
                    if other_tid == tid: continue
                    dist = time_matrix.get(f"{exit_node}_{other_tid}", 10.0)
                    spatial_synergy += 1.0 / (1.0 + dist)
                
                feasible_coalitions.append({
                    'tugs': [c['id'] for c in combo],
                    'start': sync_start,
                    'synergy': spatial_synergy
                })

        if not feasible_coalitions:
            continue

        # Sort coalitions by start time primarily
        feasible_coalitions.sort(key=lambda x: x['start'])
        
        # Calculate Regret (Difference between best and second best start time)
        best_c = feasible_coalitions[0]
        regret = (feasible_coalitions[1]['start'] - best_c['start']) if len(feasible_coalitions) > 1 else (task_tw_upper[t_idx] - best_c['start'])
        
        task_proposals.append({
            'tid': tid,
            'op': AppendTaskOperator(tugboat_ids=best_c['tugs'], task_id=tid, start_time=best_c['start']),
            'regret': regret,
            'synergy': best_c['synergy'],
            'urgency': 1.0 / (1.0 + task_tw_upper[t_idx] - best_c['start'])
        })

    if not task_proposals:
        return None, {}

    # 5. Final Selection Logic
    # Weighted score combining Regret (don't lose this task), Synergy (good for future), and Urgency
    for p in task_proposals:
        p['final_score'] = (p['regret'] * 1.5) + (p['synergy'] * 0.5) + (p['urgency'] * 2.0)
    
    task_proposals.sort(key=lambda x: x['final_score'], reverse=True)
    
    return task_proposals[0]['op'], {}
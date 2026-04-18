from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def dynamic_cluster_regret_h4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Cluster Regret Heuristic (DCR).
    
    Strategy:
    1. Calculates 'Regret' for uncompleted tasks (difference between best and second-best coalition costs).
    2. Uses a 'Base Pressure Index' to balance departures across multiple bases.
    3. Optimizes coalitions based on HP-matching efficiency to minimize wasted energy.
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

    # 3. Pre-calculate Tugboat States and Base Pressure
    tug_states = []
    base_count = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_count[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    # Calculate Base Pressure Index (0.0 to 1.0)
    base_pressure = {b_id: base_count[b_id] / base_caps[abs(b_id)-1] for b_id in base_count}

    # 4. Evaluate Tasks using Regret Logic
    task_evaluations = []
    
    # Analyze a subset of uncompleted tasks to find high-regret candidates
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    target_tasks = uncompleted[:12] 

    for tid in target_tasks:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base capacity check for new departures
            if not routes[k] and base_count[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            if finish_time + time_matrix[ret_key] > horizon: continue
            
            # Fuel check
            f_needed = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                       (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            if tug['fuel'] + f_needed > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 'start': start_time,
                'fuel_inc': f_needed - (time_matrix[ret_key] * tug_betas[k] * tug['hp']), # Cost to reach and serve
                'is_new': (not routes[k])
            })

        if not feasible_tugs: continue

        # Find best and second best coalitions (Simplified Regret)
        coalition_scores = []
        # Sort by individual efficiency: (Fuel Increment / HP)
        feasible_tugs.sort(key=lambda x: x['fuel_inc'] / x['hp'])
        
        # Heuristic check: try to find valid coalitions
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            # Check a small window of efficient tugs to keep it fast
            for combo in combinations(feasible_tugs[:6], r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check horizon for all
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_states[c['id']]['b_id'])}"] > horizon for c in combo):
                    continue

                # Score: Fuel + HP Waste + Base Pressure Penalty
                fuel_score = sum(c['fuel_inc'] for c in combo)
                hp_waste = total_hp - task_hp_req[t_idx]
                bp_penalty = sum(base_pressure[tug_states[c['id']]['b_id']] * 500 for c in combo if c['is_new'])
                
                total_score = fuel_score + (hp_waste * 10) + bp_penalty
                coalition_scores.append({'tugs': [c['id'] for c in combo], 'start': sync_start, 'score': total_score})

        if coalition_scores:
            coalition_scores.sort(key=lambda x: x['score'])
            best = coalition_scores[0]
            # Regret = Second best score - Best score. If no second best, high regret.
            regret = (coalition_scores[1]['score'] - best['score']) if len(coalition_scores) > 1 else 2000.0
            
            # Priority = Regret + Urgency
            urgency_weight = (1.0 - (task_tw_upper[t_idx] / horizon)) * 1000
            task_evaluations.append({
                'tid': tid, 
                'op': AppendTaskOperator(best['tugs'], tid, best['start']),
                'priority': regret + urgency_weight
            })

    # 5. Return the operator with the highest combined regret and urgency
    if not task_evaluations:
        return None, {}
    
    task_evaluations.sort(key=lambda x: x['priority'], reverse=True)
    return task_evaluations[0]['op'], {}
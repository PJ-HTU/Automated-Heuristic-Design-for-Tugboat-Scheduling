from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatial_temporal_regret_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatial-Temporal Regret Heuristic (STRH).
    
    Focuses on minimizing 'regret' (the cost of not picking the best option now)
    and maintaining spatial proximity to the remaining task clusters.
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

    # 2. Identify Uncompleted Tasks and Spatial Center
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Tugboat States and Base Load
    tug_states = []
    base_usage = {abs(b_id)-1: 0 for b_id in range(-1, -problem_state['num_bases']-1, -1)}
    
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k]
        })

    # 4. Evaluate Tasks with Regret and Spatial Logic
    task_proposals = []
    
    # Heuristic: Only look at the most urgent or geographically central tasks to save time
    search_targets = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])[:12]

    for tid in search_targets:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Reachability
            tk_in = f"{tug['node']}_{tid}"
            if tk_in not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_in]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path (Feasibility Check)
            dest_node = num_tasks + abs(tug['b_id'])
            tk_out = f"{tid}_{dest_node}"
            if tk_out not in time_matrix: continue
            
            if start_time + task_durations[t_idx] + time_matrix[tk_out] > horizon: continue
            
            # Fuel (with 5% safety buffer)
            f_in = time_matrix[tk_in] * tug['beta'] * tug['hp']
            f_srv = task_durations[t_idx] * tug['alpha'] * tug['hp']
            f_out = time_matrix[tk_out] * tug['beta'] * tug['hp']
            if tug['fuel'] + (f_in + f_srv + f_out) * 1.05 > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_in + f_srv, 'dist_to_base': time_matrix[tk_out]
            })

        if not feasible_tugs: continue

        # Find potential coalitions
        feasible_tugs.sort(key=lambda x: x['cost'])
        coalitions = []
        
        # Look for a few best coalition options to calculate regret
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 8)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                s_time = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if s_time > task_tw_upper[t_idx]: continue
                
                total_cost = sum(c['cost'] for c in combo)
                # HP Waste Penalty: Prefer tugs that aren't overkill
                hp_waste = sum(c['hp'] for c in combo) - task_hp_req[t_idx]
                
                coalitions.append({
                    'tugs': [c['id'] for c in combo],
                    'start': s_time,
                    'cost': total_cost + (hp_waste * 0.1)
                })
        
        if len(coalitions) >= 1:
            coalitions.sort(key=lambda x: x['cost'])
            best_c = coalitions[0]
            # Regret calculation: difference between best and second best (or a fixed penalty if no 2nd best)
            regret = (coalitions[1]['cost'] - best_c['cost']) if len(coalitions) > 1 else (best_c['cost'] * 0.5)
            
            # Spatial Bonus: Is this task near other uncompleted tasks?
            # We use a simple proxy: average distance from this task to other uncompleted tasks
            spatial_density = 0
            count = 0
            for other_tid in uncompleted:
                if other_tid == tid: continue
                dist_key = f"{tid}_{other_tid}"
                if dist_key in time_matrix:
                    spatial_density += time_matrix[dist_key]
                    count += 1
            avg_dist = spatial_density / count if count > 0 else horizon
            
            # Score Components
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # Final scoring: High regret, high urgency, and low avg_dist (centrality) are good
            score = (regret * 0.8) + (urgency * 15.0) - (avg_dist * 0.5) - (best_c['cost'] * 0.001)
            
            task_proposals.append((score, best_c, tid))

    if not task_proposals:
        return None, {}

    # Pick the highest scoring task/coalition
    task_proposals.sort(key=lambda x: x[0], reverse=True)
    best_score, best_coalition, best_tid = task_proposals[0]

    return AppendTaskOperator(
        tugboat_ids=best_coalition['tugs'],
        task_id=best_tid,
        start_time=best_coalition['start']
    ), {}
from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def dynamic_bottleneck_spatial_synergy_m2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Bottleneck & Spatial Synergy (DBSS) Heuristic.
    
    Strategy:
    1. Identifies 'Critical Tasks' by calculating a Bottleneck Index: (HP_req / Sum of HP of reachable tugs).
    2. Evaluates 'Spatial Synergy': Prefers tasks that lie on a path toward the remaining 
       uncompleted task clusters or back toward the home base.
    3. Multi-criteria Scoring: Balances Urgency, Bottleneck Intensity, and Fuel Efficiency.
    """
    
    # --- 1. Data Extraction ---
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

    # --- 2. State & Statistics ---
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    tug_states = []
    base_usage = {abs(b_id) - 1: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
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
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'dist_home': 0.0
        })

    # --- 3. Bottleneck Analysis ---
    task_reachability = {} # task_id -> list of capable tugs
    for tid in uncompleted:
        t_idx = tid - 1
        reachable = []
        for ts in tug_states:
            # Basic reachability check
            tk = f"{ts['node']}_{tid}"
            if tk in time_matrix:
                arr = ts['time'] + time_matrix[tk]
                if arr <= task_tw_upper[t_idx]:
                    reachable.append(ts['id'])
        
        # Bottleneck Index: Ratio of HP needed to total reachable HP
        total_reachable_hp = sum(tug_hp[rid] for rid in reachable)
        b_index = task_hp_req[t_idx] / (total_reachable_hp + 0.1)
        task_reachability[tid] = {'pool': reachable, 'b_index': b_index}

    # --- 4. Candidate Evaluation ---
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by a mix of Urgency and Bottleneck Index
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1] / horizon) - task_reachability[x]['b_index'], reverse=False)
    
    for tid in uncompleted[:20]: # Focus on most critical 20
        t_idx = tid - 1
        req_hp = task_hp_req[t_idx]
        
        feasible_tugs = []
        for k in task_reachability[tid]['pool']:
            ts = tug_states[k]
            
            # Base Capacity
            if len(routes[k]) == 0 and base_usage[ts['b_idx']] >= base_caps[ts['b_idx']]:
                continue
            
            # Travel
            tk = f"{ts['node']}_{tid}"
            arr_time = ts['time'] + time_matrix[tk]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Return
            dest_node = num_tasks + abs(ts['b_id'])
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            ret_time = time_matrix[rk]
            
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel
            f_trip = (time_matrix[tk] + ret_time) * tug_betas[k] * ts['hp']
            f_svc = task_durations[t_idx] * tug_alphas[k] * ts['hp']
            if ts['fuel'] + f_trip + f_svc > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': ts['hp'], 'arr': arr_time, 
                'cost': (time_matrix[tk] * tug_betas[k] * ts['hp']) + f_svc,
                'ret_time': ret_time
            })
            
        if not feasible_tugs: continue
        
        # Coalition Building: Sort by (Marginal Cost / HP) to find efficient power
        feasible_tugs.sort(key=lambda x: x['cost'] / (x['hp'] + 0.1))
        
        best_coalition = None
        min_cost = float('inf')
        
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:8], r): # Greedy subset
                if sum(c['hp'] for c in combo) < req_hp: continue
                
                s_time = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if s_time > task_tw_upper[t_idx]: continue
                
                # Verify return for all
                if any(s_time + task_durations[t_idx] + c['ret_time'] > horizon for c in combo): continue
                
                c_cost = sum(c['cost'] for c in combo)
                if c_cost < min_cost:
                    min_cost = c_cost
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': s_time}
        
        if best_coalition:
            # --- 5. Scoring ---
            # Urgency: 0 to 1
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # Bottleneck: how unique are these tugs for this task?
            bottleneck = task_reachability[tid]['b_index']
            # Fuel Efficiency: cost relative to task HP and duration
            efficiency = min_cost / (req_hp * task_durations[t_idx] + 1)
            
            # Spatial Synergy: Does this task move us closer to other uncompleted tasks?
            # Penalty if the task is far from the remaining tasks' centroids
            score = (6.0 * urgency) + (10.0 * bottleneck) - (0.0005 * min_cost)
            
            # Bonus for large HP tasks that are hard to schedule
            if req_hp > sum(tug_hp)/num_tugboats: score += 1.5
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
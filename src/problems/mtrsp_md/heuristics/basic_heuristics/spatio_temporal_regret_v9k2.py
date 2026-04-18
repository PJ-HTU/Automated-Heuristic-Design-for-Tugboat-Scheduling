from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Collaborative Spatio-Temporal Regret Heuristic (v9k2)
    
    This heuristic focuses on 'Regret'—the cost of NOT scheduling a task now.
    It identifies tasks with limited feasible tugboat coalitions and prioritizes 
    them to prevent future infeasibility.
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

    # 2. Identify Uncompleted Tasks
    uncompleted_ids = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted_ids:
        return None, {}

    # 3. Compute Tugboat States
    tug_states = []
    base_usage = {abs(b) - 1: 0 for b in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'k': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'cap': tug_fuel_cap[k]
        })

    # 4. Evaluate Tasks and Find Regret
    task_candidates = []
    
    # To keep it efficient, we look at a subset of tasks if the problem is huge
    search_list = sorted(uncompleted_ids, key=lambda x: task_tw_upper[x-1])[:25]

    for tid in search_list:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['k']
            # Base constraint
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Reachability
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[tk]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            # Return Home
            dest = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{dest}"
            if rk not in time_matrix: continue
            ret_t = time_matrix[rk]
            if start + task_durations[t_idx] + ret_t > horizon: continue
            
            # Fuel
            f_req = (time_matrix[tk] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_t * tug_betas[k] * tug['hp'])
            if tug['fuel'] + f_req > tug['cap']: continue
            
            feasible_tugs.append({
                'k': k, 'hp': tug['hp'], 'arr': arr, 
                'cost': (time_matrix[tk] * tug_betas[k] * tug['hp']) + (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            })
            
        if not feasible_tugs: continue
        
        # Build potential coalitions for this task
        # Strategy: Sort by (arrival + normalized cost)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['cost']/x['hp']))
        
        coalitions = []
        # Sample coalitions to estimate regret
        max_r = min(len(feasible_tugs), task_max_vessels[t_idx])
        for r in range(1, max_r + 1):
            # Use a greedy approach to find the best coalition for this size r
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 6)], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                c_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if c_start > task_tw_upper[t_idx]: continue
                
                c_cost = sum(c['cost'] for c in combo)
                coalitions.append({'tugs': [c['k'] for c in combo], 'start': c_start, 'cost': c_cost})
        
        if not coalitions: continue
        
        coalitions.sort(key=lambda x: x['cost'])
        best_c = coalitions[0]
        
        # Regret calculation: Cost difference between 1st and 2nd best coalition
        # If only one coalition exists, regret is high (bottleneck)
        regret = (coalitions[1]['cost'] - best_c['cost']) if len(coalitions) > 1 else best_c['cost'] * 0.5
        
        # Urgency factor: How close is the best start time to the deadline?
        slack = task_tw_upper[t_idx] - best_c['start']
        urgency = 1.0 / (slack + 0.1)
        
        # Global selection score
        task_candidates.append({
            'tid': tid,
            'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start']),
            'score': regret * 0.4 + urgency * 500.0 # Weight urgency heavily for MTRSP
        })

    if not task_candidates:
        return None, {}
        
    # Pick the task with the highest regret/urgency score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}
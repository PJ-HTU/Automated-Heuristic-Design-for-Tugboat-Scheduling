from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def collaborative_regret_spatial_m4n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Collaborative Regret-Based Spatial Heuristic (CRSH).
    
    Strategy:
    1. Regret Analysis: Identifies tasks that have a high 'cost of delay' by comparing 
       the best and second-best available tugboat coalitions.
    2. Spatial-Temporal Clustering: Prioritizes tasks that are geographically 
       isolated or near their 'home' base clusters to reduce deadhead transit.
    3. Coalition Balancing: Uses a marginal horsepower efficiency metric to 
       select the smallest, most efficient group of tugs.
    """
    
    # 1. Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_k = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_caps = problem_state['base_capacity']
    horizon = problem_state['planning_horizon']
    
    EPS = 1e-5

    # 2. State Reconstruction
    base_usage = {b: 0 for b in range(-problem_state['num_bases'], 0)}
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if sol.routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in sol.routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_beta[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alpha[k] * tug_hp[k]
                c_time = sol.task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': home_base})

    completed = set(sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed]
    if not uncompleted:
        return None, {}

    # 3. Candidate Evaluation with Regret Logic
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            state = tug_states[k]
            # Base Capacity check for new departures
            if state['time'] < EPS and base_usage[state['base']] >= base_caps[abs(state['base'])-1]:
                continue
            
            # Reachability & Timing
            tk = f"{state['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr = state['time'] + time_matrix[tk]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx] + EPS: continue
            
            # Return Feasibility
            dest = num_tasks + abs(state['base'])
            rk = f"{tid}_{dest}"
            if rk not in time_matrix: continue
            if start + task_durations[t_idx] + time_matrix[rk] > horizon + EPS: continue
            
            # Fuel Consumption
            f_in = time_matrix[tk] * tug_beta[k] * tug_hp[k]
            f_srv = task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
            f_out = time_matrix[rk] * tug_beta[k] * tug_hp[k]
            
            if state['fuel'] + f_in + f_srv + f_out > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({'id': k, 'arr': arr, 'cost': f_in + f_srv, 'hp': state['hp']})

        if not feasible_tugs: continue

        # Find potential coalitions (Greedy subset to estimate regret)
        # Sort by cost efficiency: Fuel per HP
        feasible_tugs.sort(key=lambda x: x['cost'] / (x['hp'] + 0.1))
        
        possible_coalitions = []
        # Sample coalitions to find best and second best
        for r in range(1, min(len(feasible_tugs), task_max_k[t_idx]) + 1):
            subset = feasible_tugs[:r+1] # Look at slightly more to find alternatives
            for combo in combinations(subset, r):
                if sum(c['hp'] for c in combo) >= task_min_hp[t_idx] - EPS:
                    sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    if sync_start <= task_tw_upper[t_idx] + EPS:
                        total_cost = sum(c['cost'] for c in combo)
                        possible_coalitions.append({'tugs': [c['id'] for c in combo], 'cost': total_cost, 'start': sync_start})
        
        if possible_coalitions:
            possible_coalitions.sort(key=lambda x: x['cost'])
            best = possible_coalitions[0]
            # Regret is the cost difference to the next best coalition
            regret = (possible_coalitions[1]['cost'] - best['cost']) if len(possible_coalitions) > 1 else 5000.0
            
            # Spatial factor: distance from home base to minimize dispersion
            base_dist = time_matrix.get(f"{tug_base_map[best['tugs'][0]]}_{tid}", 1.0)
            
            task_candidates.append({
                'tid': tid,
                'op': AppendTaskOperator(best['tugs'], tid, best['start']),
                'regret': regret,
                'cost': best['cost'],
                'urgency': (horizon - task_tw_upper[t_idx]) / horizon,
                'spatial': 1.0 / (base_dist + 0.5)
            })

    if not task_candidates:
        return None, {}

    # 4. Final Selection using Weighted Multi-Criteria
    # We want High Regret, High Urgency, and High Spatial Proximity
    for cand in task_candidates:
        cand['final_score'] = (cand['regret'] * 0.4) + (cand['urgency'] * 3000.0) + (cand['spatial'] * 500.0)

    task_candidates.sort(key=lambda x: x['final_score'], reverse=True)
    
    return task_candidates[0]['op'], {}
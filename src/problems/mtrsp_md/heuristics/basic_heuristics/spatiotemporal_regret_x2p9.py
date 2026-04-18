from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatiotemporal_regret_x2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatiotemporal Regret-Based Coalition Heuristic (SRCH).
    
    This heuristic identifies tasks that are 'at risk' by calculating a regret-like 
    score between the best and second-best coalition options, while accounting 
    for base-specific resource pressure and horsepower matching efficiency.
    """
    
    # 1. Extract Problem Data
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

    # 3. Assess Tugboat Availability and Base Load
    tug_states = []
    base_current_load = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_current_load[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'is_new': (len(routes[k]) == 0)
        })

    # 4. Evaluate Tasks for Regret and Suitability
    task_candidates = []
    
    # We look at a broader window than pure urgency to find regret
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_scope = uncompleted[:25] 

    for tid in search_scope:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            # Base Capacity check for first-time departures
            if tug['is_new'] and base_current_load[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Reachability and Timing
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return Path
            dest_node = num_tasks + abs(tug['b_id'])
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            
            if start_time + task_durations[t_idx] + time_matrix[rk] > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[tk] * tug_betas[tug['id']] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[tug['id']] * tug['hp']) + \
                    (time_matrix[rk] * tug_betas[tug['id']] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[tug['id']]: continue
            
            feasible_tugs.append({
                'id': tug['id'], 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_req - (time_matrix[rk] * tug_betas[tug['id']] * tug['hp']) # Cost to complete
            })

        if not feasible_tugs: continue

        # Find potential coalitions
        coalitions = []
        # Sort tugs by 'efficiency' (cost per HP)
        feasible_tugs.sort(key=lambda x: x['cost'] / (x['hp'] + 0.1))
        
        # Heuristic search for coalitions: check small r and tight HP matches
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            # Check a few best-cost combinations
            for combo in combinations(feasible_tugs[:min(len(feasible_tugs), 8)], r):
                if sum(c['hp'] for c in combo) >= task_hp_req[t_idx]:
                    s_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    total_c = sum(c['cost'] for c in combo)
                    hp_waste = sum(c['hp'] for c in combo) - task_hp_req[t_idx]
                    coalitions.append({'tugs': [c['id'] for c in combo], 'start': s_start, 'cost': total_c, 'waste': hp_waste})
        
        if not coalitions: continue
        coalitions.sort(key=lambda x: (x['cost'], x['waste']))
        
        # Calculate Regret (Difference between best and second best cost)
        regret = (coalitions[1]['cost'] - coalitions[0]['cost']) if len(coalitions) > 1 else coalitions[0]['cost'] * 0.5
        
        task_candidates.append({
            'tid': tid, 
            'best_coalition': coalitions[0], 
            'regret': regret,
            'urgency': (horizon - task_tw_upper[t_idx]) / horizon,
            'hp_req': task_hp_req[t_idx]
        })

    if not task_candidates:
        return None, {}

    # 5. Final Selection Scoring
    # High regret + High Urgency + Resource Pressure
    best_op = None
    best_final_score = -float('inf')
    
    for cand in task_candidates:
        # Base pressure: are the tugs in this coalition coming from bases that are nearly full?
        base_pressure = 0.0
        for tug_id in cand['best_coalition']['tugs']:
            b_idx = tug_states[tug_id]['b_idx']
            if tug_states[tug_id]['is_new']:
                base_pressure += (base_current_load[b_idx] / base_caps[b_idx])

        # Composite score
        # 1. Regret (Primary for coverage of difficult instances)
        # 2. Urgency (Standard deadline)
        # 3. HP Requirement (Prioritize harder-to-satisfy tasks)
        # 4. Base pressure penalty
        score = (1.5 * cand['regret'] / 1000.0) + (6.0 * cand['urgency']) + (0.5 * cand['hp_req'] / 1000.0) - (1.0 * base_pressure)
        
        if score > best_final_score:
            best_final_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=cand['best_coalition']['tugs'],
                task_id=cand['tid'],
                start_time=cand['best_coalition']['start']
            )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def adaptive_spatio_temporal_regret_m2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Spatio-Temporal Regret (ASTR) Heuristic.
    
    This heuristic focuses on 'Regret' logic: prioritizing tasks that have few 
    vessel options and would suffer the most if not scheduled immediately.
    It also balances workload across bases using a dynamic pressure index.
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

    # 3. Calculate Tugboat and Base States
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'hp': tug_hp[k], 'base': b_id})

    # Base Pressure Index (Higher = more busy)
    base_pressure = {b: base_usage[b] / base_caps[abs(b)-1] for b in base_usage}

    # 4. Evaluate Feasible Coalitions for Each Task
    task_proposals = []
    for tid in uncompleted:
        t_idx = tid - 1
        hp_needed = task_hp_req[t_idx]
        
        potential_tugs = []
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['base']] >= base_caps[abs(tug['base'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['base'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_trip <= tug_fuel_cap[k]:
                # Score tug based on efficiency and base pressure
                tug_score = (f_trip * 0.1) + (base_pressure[tug['base']] * 50.0)
                potential_tugs.append({'id': k, 'arr': arr_time, 'hp': tug['hp'], 'score': tug_score})

        if not potential_tugs: continue
        
        # Sort potential tugs by their individual 'cost' to this task
        potential_tugs.sort(key=lambda x: x['score'])
        
        task_options = []
        max_v = min(len(potential_tugs), task_max_vessels[t_idx])
        
        # Heuristic search for coalitions (limited subset to keep it fast)
        search_space = potential_tugs[:min(len(potential_tugs), 10)]
        for r in range(1, max_v + 1):
            for combo in combinations(search_space, r):
                total_hp = sum(c['hp'] for c in combo)
                if total_hp < hp_needed: continue
                
                start_t = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if start_t > task_tw_upper[t_idx]: continue
                
                # Verify return time
                if any(start_t + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(tug_bases[c['id']])}"] > horizon for c in combo):
                    continue
                
                # Total coalition cost
                total_score = sum(c['score'] for c in combo)
                # Add penalty for HP waste and sync idle time
                waste_penalty = (total_hp - hp_needed) * 0.5
                sync_penalty = sum(start_t - c['arr'] for c in combo) * 2.0
                
                final_cost = total_score + waste_penalty + sync_penalty
                task_options.append({'tugs': [c['id'] for c in combo], 'start': start_t, 'cost': final_cost})
        
        if task_options:
            task_options.sort(key=lambda x: x['cost'])
            # Regret is the difference between best and second best option
            # If only one option, regret is high
            regret = (task_options[1]['cost'] - task_options[0]['cost']) if len(task_options) > 1 else task_options[0]['cost']
            
            # Urgency factor
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            
            # Final ranking score: blend of immediate cost, regret, and urgency
            rank_score = (regret * 0.4) + (urgency * 100.0) - (task_options[0]['cost'] * 0.1)
            
            task_proposals.append({
                'tid': tid, 
                'op': AppendTaskOperator(task_options[0]['tugs'], tid, task_options[0]['start']),
                'score': rank_score
            })

    # 5. Return Best Operator
    if not task_proposals:
        return None, {}
    
    task_proposals.sort(key=lambda x: x['score'], reverse=True)
    return task_proposals[0]['op'], {}
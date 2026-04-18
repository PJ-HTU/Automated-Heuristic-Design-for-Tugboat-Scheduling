from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def collaborative_slack_efficiency_b4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Collaborative Slack-Efficiency Balancing (CSEB) - Version b4k9
    
    This heuristic focuses on the 'Efficiency-Flexibility' trade-off. It prioritizes 
    tasks based on their temporal slack and the specific fuel-efficiency of tugboat 
    coalitions relative to the horsepower they provide.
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
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Assess Current Tugboat & Base Status
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(1, num_tasks + 1)} # Using absolute base indexing
    # Mapping base indices (-1, -2...) to 0-based for base_caps
    base_load = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_load[b_idx] += 1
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

    # 4. Candidate Evaluation
    proposals = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Departure constraint
            if not routes[k] and base_load[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            tk_key = f"{tug['node']}_{tid}"
            if tk_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return-to-base check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            fuel_trip = (time_matrix[tk_key] * tug_betas[k] * tug['hp']) + \
                        (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                        (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + fuel_trip <= tug['cap'] and early_start + task_durations[t_idx] + time_matrix[ret_key] <= horizon:
                feasible_tugs.append({
                    'id': k, 'arr': arr_time, 'start': early_start, 
                    'fuel_inc': (time_matrix[tk_key] * tug_betas[k] * tug['hp']) + (task_durations[t_idx] * tug_alphas[k] * tug['hp']),
                    'hp': tug['hp'], 'ret_fuel': time_matrix[ret_key] * tug_betas[k] * tug['hp']
                })

        if not feasible_tugs: continue

        # Find best coalition using Efficiency Index
        feasible_tugs.sort(key=lambda x: x['fuel_inc'] / (x['hp'] + 0.1))
        
        best_coalition = None
        min_coalition_score = float('inf')
        
        # Limit search space for performance
        search_subset = feasible_tugs[:min(len(feasible_tugs), 10)]
        
        for r in range(1, min(len(search_subset), task_max_vessels[t_idx]) + 1):
            for combo in combinations(search_subset, r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                start_time = max(max(c['start'] for c in combo), task_tw_lower[t_idx])
                if start_time > task_tw_upper[t_idx]: continue
                
                # Check if all can return
                valid_return = True
                total_fuel = 0
                for c in combo:
                    ret_time = time_matrix[f"{tid}_{num_tasks + abs(tug_states[c['id']]['b_id'])}"]
                    if start_time + task_durations[t_idx] + ret_time > horizon:
                        valid_return = False
                        break
                    total_fuel += c['fuel_inc']
                
                if not valid_return: continue
                
                # Efficiency Score: Fuel consumed per HP provided
                eff_score = total_fuel / sum(c['hp'] for c in combo)
                if eff_score < min_coalition_score:
                    min_coalition_score = eff_score
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': start_time, 'eff': eff_score}

        if best_coalition:
            proposals.append({'tid': tid, 'coalition': best_coalition, 'num_feasible': len(feasible_tugs)})

    if not proposals:
        return None, {}

    # 5. Global Selection Logic
    best_op = None
    best_global_score = -float('inf')
    
    for p in proposals:
        tid = p['tid']
        t_idx = tid - 1
        coalition = p['coalition']
        
        # S1: Slack Factor (Urgency + Window Tightness)
        # Ratio of time used vs time available
        slack = task_tw_upper[t_idx] - coalition['start']
        slack_factor = 1.0 / (slack + 0.5)
        
        # S2: Efficiency Factor (Inverse of fuel/hp ratio)
        eff_factor = 1.0 / (coalition['eff'] + 1.0)
        
        # S3: Base Pressure Factor
        # Penalize using tugs from bases that are already near capacity
        base_pressure = 0.0
        for k in coalition['tugs']:
            if not routes[k]:
                b_idx = tug_states[k]['b_idx']
                base_pressure += (base_load[b_idx] + 1) / base_caps[b_idx]
        
        # S4: Scarcity Factor (Regret-like)
        scarcity = 1.0 / (p['num_feasible'] + 0.5)
        
        # Weighted Synthesis
        # High emphasis on Slack and Scarcity to ensure feasibility in tight instances
        score = (8.0 * slack_factor) + (5.0 * scarcity) + (2.5 * eff_factor) - (1.5 * base_pressure)
        
        if score > best_global_score:
            best_global_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=coalition['tugs'],
                task_id=tid,
                start_time=coalition['start']
            )

    return best_op, {}
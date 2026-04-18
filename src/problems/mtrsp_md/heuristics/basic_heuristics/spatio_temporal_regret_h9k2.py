from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_h9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Informed Heuristic (STRIH)
    
    This heuristic focuses on 'regret' (the cost of not picking a task now) and 
    'return-continuity' (how well a task fits into a tugboat's path back to its base).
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

    # 3. Calculate Tugboat States and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'beta': tug_betas[k], 'alpha': tug_alphas[k]
        })

    # 4. Task Analysis: Find feasible coalitions and calculate Regret
    task_proposals = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            tk_key = f"{tug['node']}_{tid}"
            if tk_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            fuel_leg = (time_matrix[tk_key] * tug['beta'] * tug['hp']) + (task_durations[t_idx] * tug['alpha'] * tug['hp'])
            fuel_ret = (ret_time * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + fuel_leg + fuel_ret > tug_fuel_cap[k]: continue
            
            feasible_tugs_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': fuel_leg, 'ret_dist': ret_time, 'b_id': tug['b_id']
            })

        if not feasible_tugs_for_task: continue

        # Sort tugs by a blend of immediate cost and return-home readiness
        feasible_tugs_for_task.sort(key=lambda x: (x['cost'] + 0.2 * x['ret_dist'] * x['hp'] * tug_betas[x['id']]))
        
        # Build the best coalition for this task
        sel_tugs, cur_hp, max_arr = [], 0.0, 0.0
        for ft in feasible_tugs_for_task:
            if len(sel_tugs) >= task_max_vessels[t_idx]: break
            sel_tugs.append(ft)
            cur_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if cur_hp >= task_hp_req[t_idx]: break
            
        if cur_hp >= task_hp_req[t_idx]:
            sync_start = max(max_arr, task_tw_lower[t_idx])
            total_cost = sum(t['cost'] for t in sel_tugs)
            
            # Calculate Resource Slack Index (RSI)
            total_avail_hp = sum(t['hp'] for t in feasible_tugs_for_task)
            rsi = total_avail_hp / (task_hp_req[t_idx] + 1e-6)
            
            task_proposals.append({
                'tid': tid,
                'tugs': [t['id'] for t in sel_tugs],
                'start_time': sync_start,
                'cost': total_cost,
                'rsi': rsi,
                'deadline': task_tw_upper[t_idx],
                'hp_req': task_hp_req[t_idx]
            })

    if not task_proposals:
        return None, {}

    # 5. Scoring with Regret and Bottleneck Focus
    best_op = None
    best_score = -float('inf')
    
    for prop in task_proposals:
        # A: Urgency (0 to 10)
        urgency = 10.0 * (1.0 - (prop['deadline'] - prop['start_time']) / horizon)
        
        # B: Bottleneck Factor (Inverse of RSI)
        # If rsi is low (near 1.0), this task is a critical bottleneck
        bottleneck = 8.0 / (prop['rsi'] + 0.2)
        
        # C: Efficiency (Normalized Fuel Cost)
        # Penalty for high fuel consumption relative to task work
        efficiency = -2.0 * (prop['cost'] / (prop['hp_req'] * (sum(task_durations)/num_tasks) * (sum(tug_alphas)/num_tugboats) + 1e-6))
        
        # D: Regret Proxy
        # If this task has a very tight window and high HP, its regret is higher
        regret_proxy = 2.0 if prop['rsi'] < 1.5 and prop['deadline'] < horizon * 0.5 else 0.0
        
        score = urgency + bottleneck + efficiency + regret_proxy
        
        if score > best_score:
            best_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=prop['tugs'],
                task_id=prop['tid'],
                start_time=prop['start_time']
            )

    return best_op, {}
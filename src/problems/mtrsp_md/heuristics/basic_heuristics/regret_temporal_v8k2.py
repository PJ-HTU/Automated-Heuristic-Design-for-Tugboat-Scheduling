from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def regret_temporal_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Multi-Factor Regret-Based Spatio-Temporal Heuristic (RSTH).
    
    This heuristic focuses on 'Regret' logic (the cost of not picking a task now) 
    and 'Temporal Synchronization' (minimizing idle wait time for collaborative tasks).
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
    base_usage = {b_idx: 0 for b_idx in range(1, len(base_caps) + 1)}
    
    for k in range(num_tugboats):
        base_id = tug_bases[k] # e.g. -1
        b_idx = abs(base_id)
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(base_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(base_id)
            for tid in routes[k]:
                travel_key = f"{prev}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += (t_travel * tug_betas[k] * tug_hp[k]) + (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': base_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    # 4. Evaluate Tasks based on Regret and Synchronization
    task_candidates = []
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']-1]:
                continue
            
            # Reachability & Time Windows
            tk = f"{tug['node']}_{tid}"
            if tk not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[tk]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path and Fuel
            dest_node = num_tasks + tug['b_idx']
            rk = f"{tid}_{dest_node}"
            if rk not in time_matrix: continue
            
            ret_time = time_matrix[rk]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            f_trip = (time_matrix[tk] * tug_betas[k] * tug_hp[k]) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                     (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            
            feasible_for_task.append({
                'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                'cost': f_trip - (ret_time * tug_betas[k] * tug_hp[k])
            })
            
        if not feasible_for_task: continue
        
        # Build potential coalitions
        # Sort by arrival time to minimize synchronization delay
        feasible_for_task.sort(key=lambda x: x['arr'])
        
        coalitions = []
        # Simple sliding window to find coalitions with similar arrival times
        for i in range(len(feasible_for_task)):
            current_coalition = []
            c_hp = 0.0
            for j in range(i, len(feasible_for_task)):
                current_coalition.append(feasible_for_task[j])
                c_hp += feasible_for_task[j]['hp']
                if c_hp >= task_hp_req[t_idx] or len(current_coalition) >= task_max_vessels[t_idx]:
                    break
            
            if c_hp >= task_hp_req[t_idx] and len(current_coalition) <= task_max_vessels[t_idx]:
                max_arr = max(c['arr'] for c in current_coalition)
                total_cost = sum(c['cost'] for c in current_coalition)
                coalitions.append({'tugs': current_coalition, 'start': max(max_arr, task_tw_lower[t_idx]), 'cost': total_cost})
        
        if not coalitions: continue
        
        # Sort coalitions by (cost + start_time penalty)
        coalitions.sort(key=lambda x: x['cost'] + (x['start'] * 10))
        
        # Regret calculation (difference between best and second best coalition cost)
        regret = (coalitions[1]['cost'] - coalitions[0]['cost']) if len(coalitions) > 1 else 500.0
        
        # Urgency: Time left until deadline
        slack = task_tw_upper[t_idx] - coalitions[0]['start']
        urgency = 1.0 - (slack / horizon)
        
        # Score combining Regret, Urgency and Cost
        # Higher score = higher priority
        score = (regret * 0.2) + (urgency * 50.0) - (coalitions[0]['cost'] * 0.001)
        
        task_candidates.append({
            'op': AppendTaskOperator(
                tugboat_ids=[c['id'] for c in coalitions[0]['tugs']],
                task_id=tid,
                start_time=coalitions[0]['start']
            ),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # Pick the candidate with the highest urgency-regret score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}
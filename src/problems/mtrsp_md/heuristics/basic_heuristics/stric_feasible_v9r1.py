from src.problems.mtrsp_md.components import *
import math

def stric_feasible_v9r1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret-Informed Coalition (STRIC) - Feasibility Corrected.
    
    Priority: 
    1. Strict Fuel Capacity (Path to Task + Path to Base).
    2. Strict Base Capacity (Global dispatch limit).
    3. Strict Time Window and Planning Horizon adherence.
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

    # 3. Pre-calculate Tugboat States and Base Usage
    # Base IDs are -1, -2, ...
    base_usage = {b: 0 for b in range(-1, -len(base_caps)-1, -1)}
    tug_states = []
    
    for k in range(num_tugboats):
        b_origin = tug_bases[k]
        b_dest = num_tasks + abs(b_origin)
        
        c_time = 0.0
        c_fuel = 0.0
        c_node = str(b_origin)
        
        if routes[k]:
            base_usage[b_origin] += 1
            prev_node = str(b_origin)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_origin': b_origin, 'b_dest': b_dest, 'hp': tug_hp[k], 
            'is_used': len(routes[k]) > 0
        })

    # 4. Evaluate Coalitions for Tasks
    task_proposals = []
    # Limit search for efficiency but keep enough for regret calculation
    eval_subset = sorted(uncompleted, key=lambda x: task_tw_upper[x-1])[:20]

    for tid in eval_subset:
        t_idx = tid - 1
        feasible_tugs = []
        
        for ts in tug_states:
            k = ts['id']
            # Base Capacity Check: Only if tugboat is starting its first task
            if not ts['is_used'] and base_usage[ts['b_origin']] >= base_caps[abs(ts['b_origin'])-1]:
                continue
            
            # 1. Reachability & Time Window
            travel_key = f"{ts['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[travel_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # 2. Return to Base & Planning Horizon
            ret_key = f"{tid}_{ts['b_dest']}"
            if ret_key not in time_matrix: continue
            
            finish_time = earliest_start + task_durations[t_idx]
            if finish_time + time_matrix[ret_key] > horizon: continue
            
            # 3. Fuel Capacity (Current + Travel to Task + Service + Return to Base)
            # CRITICAL: We must ensure the boat can return to base AFTER this task
            f_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_to_base = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            if ts['fuel'] + f_to_task + f_service + f_to_base > tug_fuel_cap[k]:
                continue
            
            # Marginal cost for ranking (transit + service)
            marginal_cost = f_to_task + f_service
            feasible_tugs.append({
                'id': k, 'hp': ts['hp'], 'arr': arr_time, 'cost': marginal_cost
            })

        if not feasible_tugs:
            continue
            
        # Greedy Coalition Building
        feasible_tugs.sort(key=lambda x: x['cost'])
        coalitions_for_task = []
        
        # Try a few seeds for diverse coalitions
        for start_idx in range(min(len(feasible_tugs), 3)):
            current_c = []
            total_hp = 0.0
            max_arr = 0.0
            total_cost = 0.0
            
            for j in range(start_idx, len(feasible_tugs)):
                t_info = feasible_tugs[j]
                if len(current_c) >= task_max_vessels[t_idx]: break
                
                current_c.append(t_info['id'])
                total_hp += t_info['hp']
                max_arr = max(max_arr, t_info['arr'])
                total_cost += t_info['cost']
                
                if total_hp >= task_hp_req[t_idx]: break
            
            if total_hp >= task_hp_req[t_idx]:
                start_t = max(max_arr, task_tw_lower[t_idx])
                coalitions_for_task.append({'tugs': current_c, 'start': start_t, 'cost': total_cost})

        if coalitions_for_task:
            coalitions_for_task.sort(key=lambda x: x['cost'])
            best = coalitions_for_task[0]
            # Regret calculation
            regret = (coalitions_for_task[1]['cost'] - best['cost']) if len(coalitions_for_task) > 1 else 1000.0
            
            # Score balances: Regret (Lookahead), Efficiency (Fuel), Urgency (Time Window)
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            score = (regret * 0.5) + (urgency * 200.0) - (best['cost'] * 0.01)
            task_proposals.append((score, best, tid))

    # 5. Select and Return Operator
    if not task_proposals:
        return None, {}

    # Pick the highest scoring proposal
    task_proposals.sort(key=lambda x: x[0], reverse=True)
    best_p = task_proposals[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_p[1]['tugs'],
        task_id=best_p[2],
        start_time=best_p[1]['start']
    ), {}
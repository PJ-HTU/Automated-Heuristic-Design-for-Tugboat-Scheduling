from src.problems.mtrsp_md.components import *
import math

def robust_spatio_temporal_regret_v2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Regret Heuristic.
    Fixed feasibility issues regarding fuel capacity, base arrival limits, and time propagation.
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

    # 3. Compute Precise Tugboat States
    # We must track current fuel, current time, and current node for each tugboat
    tug_info = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        curr_time = 0.0
        curr_fuel = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_betas[k] * tug_hp[k]
                
                # Service task
                t_start = task_start_times[tid]
                t_dur = task_durations[tid-1]
                curr_fuel += t_dur * tug_alphas[k] * tug_hp[k]
                curr_time = t_start + t_dur
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_info.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Feasibility Evaluation
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        possible_tugs = []
        
        for tug in tug_info:
            k = tug['id']
            b_id = tug['b_id']
            
            # C7 & C8: Base Capacity Check (Departure and Arrival)
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # Reachability
            to_key = f"{tug['node']}_{tid}"
            if to_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[to_key]
            actual_start = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Time Window
            if actual_start > task_tw_upper[t_idx]: continue
            
            # C4 & C11: Return to Home Base within Horizon
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = actual_start + task_durations[t_idx]
            total_time = finish_time + time_matrix[ret_key]
            if total_time > horizon: continue
            
            # C14: Detailed Fuel Capacity Check
            # Fuel = (Current consumed) + (Travel to new task) + (Service) + (Return to base)
            f_to = time_matrix[to_key] * tug_betas[k] * tug_hp[k]
            f_serv = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_ret = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_to + f_serv + f_ret > tug_fuel_cap[k]:
                continue
            
            possible_tugs.append({
                'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                'cost': f_to + f_serv, 'travel': time_matrix[to_key]
            })
            
        if possible_tugs:
            # Sort tugs by arrival time then cost
            possible_tugs.sort(key=lambda x: (x['arr'], x['cost']))
            task_candidates.append({
                'tid': tid, 
                'tugs': possible_tugs,
                'regret': len(possible_tugs)
            })

    if not task_candidates:
        return None, {}

    # 5. Selection Strategy (Regret + Temporal Tightness)
    task_candidates.sort(key=lambda x: (x['regret'], task_tw_lower[x['tid']-1]))
    
    for entry in task_candidates:
        tid = entry['tid']
        t_idx = tid - 1
        
        selected_ids = []
        current_hp = 0.0
        max_arr = 0.0
        
        for pt in entry['tugs']:
            selected_ids.append(pt['id'])
            current_hp += pt['hp']
            max_arr = max(max_arr, pt['arr'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
            if len(selected_ids) >= task_max_vessels[t_idx]:
                break
        
        # Final HP and vessel count check
        if current_hp >= task_hp_req[t_idx] and len(selected_ids) <= task_max_vessels[t_idx]:
            start_time = max(max_arr, task_tw_lower[t_idx])
            return AppendTaskOperator(
                tugboat_ids=selected_ids,
                task_id=tid,
                start_time=start_time
            ), {}

    return None, {}
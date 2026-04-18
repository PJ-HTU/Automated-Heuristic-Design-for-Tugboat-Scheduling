from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_spatial_synergy_m2v8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Synergy Heuristic (TSS) - Version m2v8
    
    This heuristic focuses on 'Future Reachability'. It evaluates candidates not just 
    on current cost/urgency, but on how well the tugboats are positioned spatially 
    and temporally after completing the task to serve remaining high-density clusters.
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

    # 2. Identify Uncompleted Tasks and Clustering
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # Calculate Task Density: How many other tasks overlap with this one?
    task_overlap_count = {}
    for t1 in uncompleted:
        count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check if time windows overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                count += 1
        task_overlap_count[t1] = count

    # 3. Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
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
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]})

    # 4. Search and Scoring
    best_op = None
    max_synergy_score = -float('inf')
    
    # Sort by a combination of urgency and density (Hard tasks in busy times first)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1] * 0.7 + (1.0 / (task_overlap_count[x] + 1)) * 0.3 * horizon))
    
    search_scope = uncompleted[:15]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[t_key]
            start_t = max(arr_time, task_tw_lower[t_idx])
            if start_t > task_tw_upper[t_idx]: continue
            
            # Return Home Check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            ret_t = time_matrix[ret_key]
            if start_t + task_durations[t_idx] + ret_t > horizon: continue
            
            # Fuel Check
            f_req = (time_matrix[t_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_t * tug_betas[k] * tug['hp'])
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue

            # Reachability Score: How many OTHER uncompleted tasks can this tug reach AFTER this task?
            reachability = 0
            finish_t = start_t + task_durations[t_idx]
            for other_id in uncompleted:
                if other_id == tid: continue
                move_key = f"{tid}_{other_id}"
                if move_key in time_matrix:
                    if finish_t + time_matrix[move_key] <= task_tw_upper[other_id-1]:
                        reachability += 1
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'reach': reachability, 'cost': f_req - (ret_t * tug_betas[k] * tug['hp'])
            })

        if not feasible_tugs: continue

        # Coalition Strategy: Prioritize tugs with high reachability and low cost
        feasible_tugs.sort(key=lambda x: (-x['reach'], x['cost']))
        
        best_task_coalition = None
        best_task_metric = -float('inf')
        
        combo_limit = min(len(feasible_tugs), 10)
        for r in range(1, min(combo_limit, task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:combo_limit], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Metric: High reachability, low start time, low cost per HP
                total_reach = sum(c['reach'] for c in combo)
                total_cost = sum(c['cost'] for c in combo)
                
                # Base Departure Penalty (Exponential)
                b_penalty = 0
                for c in combo:
                    if not routes[c['id']]:
                        b_idx = tug_states[c['id']]['b_idx']
                        b_penalty += math.exp(base_usage[b_idx] / base_caps[b_idx]) * 50.0

                metric = (total_reach * 100.0) - (sync_start * 2.0) - (total_cost * 0.01) - b_penalty
                
                if metric > best_task_metric:
                    best_task_metric = metric
                    best_task_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}

        if best_task_coalition:
            # Global score: combine task urgency with the coalition's future potential
            urgency_score = (horizon - task_tw_upper[t_idx]) / horizon
            global_score = (urgency_score * 500.0) + best_task_metric
            
            if global_score > max_synergy_score:
                max_synergy_score = global_score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_task_coalition['tugs'],
                    task_id=tid,
                    start_time=best_task_coalition['start']
                )

    return best_op, {}
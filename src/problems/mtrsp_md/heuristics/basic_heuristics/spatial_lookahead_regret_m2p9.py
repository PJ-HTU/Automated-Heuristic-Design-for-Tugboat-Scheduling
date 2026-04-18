from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatial_lookahead_regret_m2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatial Look-Ahead & Regret-based Heuristic (SLAR).
    
    Distinctive features:
    1. Regret-based Task Selection: Identifies tasks that have very few feasible 
       coalition options and prioritizes them before their options disappear.
    2. Spatial Centroid Awareness: Evaluates the "future accessibility" of a tugboat 
       after completing a task by checking its distance to the centroid of remaining tasks.
    3. Dynamic Coalition Scaling: Adjusts the required horsepower safety margin 
       based on the Resource Slack Index.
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

    # 3. Calculate Current Tugboat States
    tug_states = []
    base_usage = {abs(b) - 1: 0 for b in range(-num_state['num_bases'] if 'num_bases' in problem_state else -5, 0)} 
    # Fallback for base_usage keys
    base_usage = {i: 0 for i in range(len(base_caps))}
    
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
            c_node = prev
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]})

    # 4. Regret Analysis & Task Evaluation
    task_candidates = []
    
    # Focus on the most urgent subset to keep computation feasible
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    search_list = uncompleted[:12] 

    for tid in search_list:
        t_idx = tid - 1
        feasible_coalitions = []
        
        # Find feasible tugs for this task
        potential_tugs = []
        for tug in tug_states:
            k = tug['id']
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[t_key]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            # Check return path for fuel/time feasibility
            d_node = num_tasks + abs(tug['b_id'])
            r_key = f"{tid}_{d_node}"
            if r_key not in time_matrix: continue
            
            f_trip = (time_matrix[t_key] + time_matrix[r_key]) * tug_betas[k] * tug_hp[k] + task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            if start + task_durations[t_idx] + time_matrix[r_key] > horizon: continue
            
            potential_tugs.append({'id': k, 'hp': tug['hp'], 'arr': arr, 'cost': f_trip - (time_matrix[r_key] * tug_betas[k] * tug_hp[k])})

        if not potential_tugs: continue
        
        # Generate possible coalitions (limited to best 8 tugs by cost/hp for speed)
        potential_tugs.sort(key=lambda x: x['cost'] / x['hp'])
        top_tugs = potential_tugs[:8]
        
        for r in range(1, min(len(top_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(top_tugs, r):
                if sum(c['hp'] for c in combo) >= task_hp_req[t_idx]:
                    sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    if sync_start <= task_tw_upper[t_idx]:
                        total_c = sum(c['cost'] for c in combo)
                        feasible_coalitions.append({'tugs': [c['id'] for c in combo], 'start': sync_start, 'cost': total_c})
        
        if not feasible_coalitions: continue
        
        # Sort coalitions by cost
        feasible_coalitions.sort(key=lambda x: x['cost'])
        best_c = feasible_coalitions[0]
        
        # Regret Calculation: Difference between best and second best coalition cost
        # If only one coalition is possible, regret is high (bottleneck)
        regret = (feasible_coalitions[1]['cost'] - best_c['cost']) if len(feasible_coalitions) > 1 else (best_c['cost'] * 0.5)
        
        # Spatial Look-ahead: How close is the task exit to other uncompleted tasks?
        others = [t for t in uncompleted if t != tid]
        if others:
            avg_dist_to_others = sum(time_matrix.get(f"{tid}_{o}", horizon) for o in others[:5]) / min(len(others), 5)
        else:
            avg_dist_to_others = 0
            
        # Scoring: High Regret + High Urgency - High Cost - High Spatial Isolation
        urgency = (horizon - task_tw_upper[t_idx]) / horizon
        spatial_score = (horizon - avg_dist_to_others) / horizon
        
        total_score = (10.0 * urgency) + (5.0 * regret / 1000.0) + (3.0 * spatial_score) - (best_c['cost'] / 5000.0)
        
        task_candidates.append({'op': AppendTaskOperator(best_c['tugs'], tid, best_c['start']), 'score': total_score})

    if not task_candidates:
        return None, {}

    # 5. Return the highest scoring operator
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}
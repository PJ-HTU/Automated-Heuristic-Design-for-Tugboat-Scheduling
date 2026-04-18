from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_regret_slack_z7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Regret and Slack-Aware Heuristic (STRS).
    
    This heuristic combines regret-based task prioritization with a focus on 
    marginal fuel efficiency and base-specific resource preservation.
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

    # 3. Compute Tugboat States and Base Loads
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 
            'fuel': c_fuel, 'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Task Feasibility and Regret Pre-analysis
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Departure Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability check
            to_key = f"{tug['node']}_{tid}"
            if to_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[to_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return-to-home-base check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_trip = (time_matrix[to_key] + ret_time) * tug_betas[k] * tug['hp']
            f_serv = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            if tug['fuel'] + f_trip + f_serv > tug_fuel_cap[k]: continue
            
            feasible_tugs_for_task.append({
                'id': k, 'arr': arr_time, 'hp': tug['hp'], 
                'marginal_fuel': (time_matrix[to_key] * tug_betas[k] * tug['hp']) + f_serv,
                'b_id': tug['b_id'], 'travel': time_matrix[to_key]
            })
            
        if feasible_tugs_for_task:
            # Sort by marginal efficiency
            feasible_tugs_for_task.sort(key=lambda x: x['marginal_fuel'] / (x['hp'] + 1e-6))
            task_candidates.append({
                'tid': tid, 
                'tugs': feasible_tugs_for_task,
                'num_feasible': len(feasible_tugs_for_task)
            })

    if not task_candidates:
        return None, {}

    # 5. Scoring with Regret and Spatio-Temporal Efficiency
    # Prioritize tasks with fewer feasible tugs (Regret-lite)
    task_candidates.sort(key=lambda x: (x['num_feasible'], task_tw_upper[x['tid']-1]))
    
    best_op = None
    max_score = -float('inf')
    
    # Evaluate top candidates
    for entry in task_candidates[:15]:
        tid = entry['tid']
        t_idx = tid - 1
        feasible_pool = entry['tugs']
        
        # Greedy Coalition Building
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_pool:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # METRIC CALCULATION
        # 1. Scarcity Score (Inverse of feasible tugs)
        scarcity_score = 20.0 / (entry['num_feasible'] + 1)
        
        # 2. Tightness Score (Time window pressure)
        tightness = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # 3. Spatial Centroid Score (Future reachability)
        future_dist = 0.0
        reachable_count = 0
        for other in uncompleted:
            if other == tid: continue
            k_dist = f"{tid}_{other}"
            if k_dist in time_matrix:
                future_dist += time_matrix[k_dist]
                reachable_count += 1
        avg_future_dist = future_dist / reachable_count if reachable_count > 0 else horizon
        spatial_score = (horizon - avg_future_dist) / horizon
        
        # 4. Resource Slack Index (RSI)
        total_available_hp = sum(ft['hp'] for ft in feasible_pool)
        rsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        rsi_penalty = max(0, rsi - 2.0) * 0.5 # Penalize over-qualified coalitions
        
        # 5. Fuel Efficiency
        total_marginal_fuel = sum(st['marginal_fuel'] for st in selected_tugs)
        fuel_score = - (total_marginal_fuel / 5000.0)
        
        # Combined Weighted Score
        score = (scarcity_score * 0.4) + (tightness * 5.0) + (spatial_score * 3.0) + fuel_score - rsi_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[st['id'] for st in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )
            
    return best_op, {}
from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_spatial_synergy_m9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Synergy Heuristic (TSS) - Version m9x2
    
    Strategy:
    1. Spatial Lookahead: Evaluates tasks based on 'Centroid Proximity' to other uncompleted tasks.
    2. Temporal Interference: Penalizes using a tugboat for a task if that tugboat is 
       uniquely suited (spatially/temporally) for a future high-priority task.
    3. Coalition Diversity: Prefers coalitions that mix tugboats from different bases 
       to preserve base capacity and spatial coverage.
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

    # 3. Calculate Global Context
    # Centroid of uncompleted tasks to evaluate spatial positioning
    uncompleted_count = len(uncompleted)
    
    # Pre-calculate Tugboat Status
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
        tug_states.append({'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel, 'b_id': b_id, 'hp': tug_hp[k]})

    # 4. Temporal-Spatial Scoring
    best_op = None
    max_synergy_score = -float('inf')
    
    # Focus on a window of urgent tasks but evaluate them with lookahead
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    candidates = uncompleted[:min(12, len(uncompleted))]
    
    for tid in candidates:
        t_idx = tid - 1
        
        # Calculate Spatial Positioning: Average travel time from this task to all other uncompleted tasks
        # This rewards tasks that leave tugboats in "central" locations.
        future_connectivity = 0.0
        reachable_futures = 0
        for other_tid in uncompleted:
            if tid == other_tid: continue
            key = f"{tid}_{other_tid}"
            if key in time_matrix:
                future_connectivity += time_matrix[key]
                reachable_futures += 1
        avg_future_dist = future_connectivity / reachable_futures if reachable_futures > 0 else horizon
        
        # Find Feasible Tugs
        feasible_pool = []
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr = tug['time'] + time_matrix[t_key]
            start = max(arr, task_tw_lower[t_idx])
            if start > task_tw_upper[t_idx]: continue
            
            d_node = num_tasks + abs(tug['b_id'])
            r_key = f"{tid}_{d_node}"
            if r_key not in time_matrix: continue
            
            if start + task_durations[t_idx] + time_matrix[r_key] > horizon: continue
            
            f_trip = (time_matrix[t_key] + time_matrix[r_key]) * tug_betas[k] * tug['hp']
            f_serv = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            
            if tug['fuel'] + f_trip + f_serv > tug_fuel_cap[k]: continue
            
            feasible_pool.append({'id': k, 'arr': arr, 'cost': time_matrix[t_key] * tug_betas[k] * tug['hp'] + f_serv, 'b_id': tug['b_id']})

        if not feasible_pool: continue

        # Sort pool by a mix of cost and "base preservation"
        # We want to use tugboats that are already out or from under-utilized bases
        feasible_pool.sort(key=lambda x: x['cost'] + (base_usage[x['b_id']] * 50.0))
        
        # Build Coalition
        for r in range(1, min(len(feasible_pool), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_pool[:8], r): # Efficiency-focused subset
                if sum(tug_hp[c['id']] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Check return path for all
                if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(c['b_id'])}"] > horizon for c in combo):
                    continue
                
                # METRIC CALCULATION
                total_cost = sum(c['cost'] for c in combo)
                
                # 1. Urgency (0 to 1)
                urgency = (horizon - task_tw_upper[t_idx]) / horizon
                
                # 2. Spatial Synergy (Higher is better)
                # Rewarding tasks that are closer to the "future"
                spatial_score = (horizon - avg_future_dist) / horizon
                
                # 3. Base Diversity Bonus
                unique_bases = len(set(c['b_id'] for c in combo))
                diversity_bonus = (unique_bases / r) * 0.5
                
                # 4. Resource Efficiency
                efficiency = sum(tug_hp[c['id']] for c in combo) / (task_hp_req[t_idx] + 1e-6)
                efficiency_penalty = (efficiency - 1.0) * 0.2
                
                # Final Combined Score
                score = (6.0 * urgency) + (4.0 * spatial_score) + diversity_bonus - (0.0002 * total_cost) - efficiency_penalty
                
                if score > max_synergy_score:
                    max_synergy_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=[c['id'] for c in combo],
                        task_id=tid,
                        start_time=sync_start
                    )
                    
    return best_op, {}
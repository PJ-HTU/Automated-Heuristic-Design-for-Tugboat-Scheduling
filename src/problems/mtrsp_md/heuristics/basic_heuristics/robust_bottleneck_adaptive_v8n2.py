from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_bottleneck_adaptive_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Adaptive Heuristic (RBA).
    
    Improves stability by dynamically adjusting task selection priorities based on 
    global resource slack and specific base utilization. It uses a refined 
    tugboat selection logic that balances fuel, time, and base capacity.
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
    
    # Instance Statistics for Adaptation
    rsi_stat = problem_state.get('Resource Slack Index', 1.0)
    completion_rate = problem_state.get('Task Completion Rate', 0.0)

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    # Map base IDs (e.g., -1, -2) to 0-indexed capacity list
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps) - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Adaptive search scope: wider when few tasks are done
    scope_size = 20 if completion_rate < 0.5 else 12
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    search_scope = uncompleted[:scope_size]
    
    for tid in search_scope:
        t_idx = tid - 1
        feasible_pool = []
        total_hp_available = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if len(routes[k]) == 0:
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id']) - 1]:
                    continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path to specific home base destination node
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            # Merit score for tugboat selection: prioritize already-out tugs and efficient ones
            tug_merit = (f_travel + f_service) / tug['hp']
            if len(routes[k]) > 0: tug_merit *= 0.8  # Bonus for continuing a route
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'fuel_inc': f_travel + f_service, 'merit': tug_merit,
                'slack': task_tw_upper[t_idx] - start_time
            })
            total_hp_available += tug['hp']

        if not feasible_pool or total_hp_available < task_hp_req[t_idx]:
            continue

        # Resource Scarcity Index (RSI) for this task
        local_rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Build coalition using merit-based sorting
        feasible_pool.sort(key=lambda x: x['merit'])
        
        best_coalition = None
        min_coalition_cost = float('inf')
        
        # Heuristic search for coalition: try to find minimum number of tugs that satisfy HP
        for r in range(1, min(len(feasible_pool), task_max_vessels[t_idx]) + 1):
            found_r = False
            # Check a small window of the best tugs to maintain efficiency
            for combo in combinations(feasible_pool[:8], r):
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                c_cost = sum(c['fuel_inc'] for c in combo)
                if c_cost < min_coalition_cost:
                    min_coalition_cost = c_cost
                    best_coalition = {
                        'tugs': [c['id'] for c in combo], 
                        'start': sync_start, 
                        'avg_tug_slack': sum(c['slack'] for c in combo)/r
                    }
                    found_r = True
            if found_r: break # Favor smaller coalitions to save resources

        if best_coalition:
            # Multi-objective scoring with dynamic weights
            # Bottleneck weight increases when global resources are tight
            w_bottleneck = 10.0 / (rsi_stat + 0.5)
            w_urgency = 6.0
            w_slack = 2.0
            
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            bottleneck_score = 1.0 / (local_rsi + 0.1)
            
            # Base Balance Penalty: Avoid exhausting one base's capacity early
            base_penalty = 0.0
            for t_id in best_coalition['tugs']:
                if not routes[t_id]:
                    b_id = tug_states[t_id]['b_id']
                    cap = base_caps[abs(b_id)-1]
                    base_penalty += (base_usage[b_id] / cap) * 2.0

            score = (w_bottleneck * bottleneck_score) + \
                    (w_urgency * urgency) + \
                    (w_slack * (best_coalition['avg_tug_slack'] / horizon)) - \
                    (0.0005 * min_coalition_cost) - base_penalty
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
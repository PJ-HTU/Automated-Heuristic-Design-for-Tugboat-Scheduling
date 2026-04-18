from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def temporal_spatial_regret_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Temporal-Spatial Regret Heuristic (TSR).
    
    Key Features:
    1. Regret-based Task Selection: Prioritizes tasks that have the fewest feasible 
       tugboat options (opportunity cost).
    2. Spatial Clustering Factor: Favors tasks in high-density areas to minimize 
       future transit distances.
    3. Tugboat Versatility Preservation: Penalizes using high-HP/high-fuel tugboats 
       for easy tasks if alternatives exist.
    4. Adaptive Time-Window Slack: Balances urgency with the need for synchronized 
       collaborative arrivals.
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

    # 3. Pre-calculate Tugboat and Base Status
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-num_state['num_bases'], 0)} # Mapping base ID to usage
    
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
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Task Analysis: Density and Regret
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        
        # Calculate local density (how many other uncompleted tasks are nearby)
        density = 0
        for other_tid in uncompleted:
            if tid == other_tid: continue
            dist = time_matrix.get(f"{tid}_{other_tid}", 24.0)
            if dist < 2.0: density += 1
        
        # Find all feasible tugboats for this specific task
        feasible_for_task = []
        for tug in tug_states:
            k = tug['id']
            # Check base capacity if tug is starting fresh
            if len(routes[k]) == 0 and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[t_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            ret_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{ret_node}"
            if ret_key not in time_matrix: continue
            
            f_req = (time_matrix[t_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug['fuel_cap']: continue
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            feasible_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 'cost': f_req,
                'versatility': (tug['hp'] / max(tug_hp)) * (1.0 - tug['fuel']/tug['fuel_cap'])
            })
        
        if not feasible_for_task: continue
        
        # Build the best coalition for this task
        feasible_for_task.sort(key=lambda x: x['arr'])
        best_c = None
        best_c_score = -float('inf')
        
        max_r = min(len(feasible_for_task), task_max_vessels[t_idx])
        # Heuristic search for coalition
        for r in range(1, max_r + 1):
            for combo in combinations(feasible_for_task[:6], r): # Top 6 by arrival
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                # Metric: Lower cost, lower versatility waste, higher density
                total_cost = sum(c['cost'] for c in combo)
                v_waste = sum(c['versatility'] for c in combo) / r
                
                c_score = -(total_cost / 5000.0) - (v_waste * 1.5)
                if c_score > best_c_score:
                    best_c_score = c_score
                    best_c = {'tugs': [c['id'] for c in combo], 'start': sync_start}
        
        if best_c:
            # Regret Factor: tasks with fewer feasible tugs get higher priority
            regret_weight = 1.0 / (len(feasible_for_task) + 0.1)
            urgency = 1.0 - (task_tw_upper[t_idx] / horizon)
            
            final_task_score = (best_c_score) + (regret_weight * 5.0) + (urgency * 3.0) + (density * 0.2)
            task_candidates.append((final_task_score, best_c, tid))

    # 5. Return the most critical task/operator
    if not task_candidates:
        return None, {}

    task_candidates.sort(key=lambda x: x[0], reverse=True)
    winner = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=winner[1]['tugs'],
        task_id=winner[2],
        start_time=winner[1]['start']
    ), {}
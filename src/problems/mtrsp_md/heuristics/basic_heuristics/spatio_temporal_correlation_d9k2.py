from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def spatio_temporal_correlation_d9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Spatio-Temporal Correlation Heuristic (STCH) - Version d9k2
    
    This heuristic focuses on the geographical 'flow' of the fleet. It prioritizes tasks 
    that are not only urgent but also serve as 'bridge' nodes to other uncompleted tasks,
    minimizing deadhead travel in the long run.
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

    # 3. Calculate Fleet Status & Base Utilization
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
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k]
        })

    # 4. Spatio-Temporal Connectivity Analysis
    # Find tasks that are "close" to many other uncompleted tasks in time and space
    task_connectivity = {}
    for t1 in uncompleted:
        connectivity = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Travel time from t1 end to t2 start
            key = f"{t1}_{t2}"
            travel = time_matrix.get(key, horizon)
            if task_start_times.get(t1, 0) + task_durations[t1-1] + travel <= task_tw_upper[t2-1]:
                connectivity += 1
        task_connectivity[t1] = connectivity

    # 5. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Heuristic: Focus on tasks that are urgent OR highly connected
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_connectivity[x]))[:12]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            # Base capacity check
            if len(routes[tug['id']]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Reachability
            reach_key = f"{tug['node']}_{tid}"
            if reach_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[reach_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return viability
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_trip = (time_matrix[reach_key] + ret_time) * tug['beta'] * tug['hp'] + task_durations[t_idx] * tug['alpha'] * tug['hp']
            if tug['fuel'] + f_trip > tug_fuel_cap[tug['id']]: continue
            
            feasible_tugs.append({
                'id': tug['id'], 'hp': tug['hp'], 'arr': arr_time, 
                'cost': (time_matrix[reach_key] * tug['beta'] * tug['hp']) + (task_durations[t_idx] * tug['alpha'] * tug['hp'])
            })

        if not feasible_tugs: continue
        
        # Sort tugs by efficiency (Cost per HP)
        feasible_tugs.sort(key=lambda x: x['cost'] / (x['hp'] + 0.1))
        
        # Find best coalition
        best_coalition = None
        min_c_cost = float('inf')
        
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:8], r): # Top 8 for speed
                if sum(c['hp'] for c in combo) < task_hp_req[t_idx]: continue
                
                sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                if sync_start > task_tw_upper[t_idx]: continue
                
                c_cost = sum(c['cost'] for c in combo)
                if c_cost < min_c_cost:
                    min_c_cost = c_cost
                    best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}
        
        if best_coalition:
            # Scoring Components
            # 1. Urgency (Deadline)
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            # 2. Connectivity (Spatio-temporal bridge)
            conn_score = task_connectivity[tid] / max(len(uncompleted), 1)
            # 3. Efficiency (Fuel)
            # Normalize fuel: assume 1000kg is a high cost for a single task assignment
            eff_score = max(0, 1.0 - (min_c_cost / 5000.0))
            # 4. HP Demand weight
            hp_weight = task_hp_req[t_idx] / (sum(tug_hp)/num_tugboats)
            
            # Composite Score: Priority to urgent bridges with high demand
            score = (6.0 * urgency) + (4.0 * conn_score) + (2.0 * eff_score) + (1.5 * hp_weight)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
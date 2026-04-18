from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_spatio_temporal_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Correlation Heuristic (RSTCH).
    Fixes feasibility issues by precisely tracking tugboat state (fuel, time, capacity) 
    and verifying return-to-base viability for every assignment.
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

    # 3. Precise Fleet State Tracking
    tug_states = []
    # Base usage is fixed: if a tugboat has any tasks, it uses 1 capacity unit of its home base
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_id) # Start at origin node
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task entrance
                travel_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_betas[k] * tug_hp[k]
                
                # Service at task
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid) # Tugboat is now at task exit location
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k],
            'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Spatio-Temporal Connectivity Analysis
    task_connectivity = {}
    for t1 in uncompleted:
        conn = 0
        t1_exit_time = task_tw_lower[t1-1] + task_durations[t1-1]
        for t2 in uncompleted:
            if t1 == t2: continue
            travel = time_matrix.get(f"{t1}_{t2}", horizon + 1)
            if t1_exit_time + travel <= task_tw_upper[t2-1]:
                conn += 1
        task_connectivity[t1] = conn

    # 5. Evaluate Candidates
    best_op = None
    max_score = -1.0
    
    # Sort uncompleted tasks by urgency and connectivity
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_connectivity[x]))[:15]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            # Constraint (C7/C8): Base Capacity
            if not routes[tug['id']] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Constraint (C12/C13): Reachability and Time Windows
            reach_key = f"{tug['node']}_{tid}"
            if reach_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[reach_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # Constraint (C4/C11): Return to Base Viability
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            ret_travel_time = time_matrix[ret_key]
            if finish_time + ret_travel_time > horizon + 1e-6: continue
            
            # Constraint (C14): Fuel Capacity (Must include return trip)
            fuel_to_task = time_matrix[reach_key] * tug['beta'] * tug['hp']
            fuel_service = task_durations[t_idx] * tug['alpha'] * tug['hp']
            fuel_back = ret_travel_time * tug['beta'] * tug['hp']
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_back > tug['fuel_cap'] + 1e-6:
                continue
            
            feasible_tugs.append({
                'id': tug['id'], 'hp': tug['hp'], 'arr': arr_time, 
                'fuel_inc': fuel_to_task + fuel_service
            })

        if not feasible_tugs: continue
        
        # Collaborative Logic: Check (C1) and (C2)
        feasible_tugs.sort(key=lambda x: x['fuel_inc'] / (x['hp'] + 1e-6))
        
        best_coalition = None
        min_coalition_fuel = float('inf')
        
        # Try finding the smallest valid coalition for this task
        for r in range(1, min(len(feasible_tugs), task_max_vessels[t_idx]) + 1):
            for combo in combinations(feasible_tugs[:6], r): # Limit search for speed
                if sum(c['hp'] for c in combo) >= task_hp_req[t_idx]:
                    sync_start = max(max(c['arr'] for c in combo), task_tw_lower[t_idx])
                    if sync_start <= task_tw_upper[t_idx]:
                        total_f = sum(c['fuel_inc'] for c in combo)
                        if total_f < min_coalition_fuel:
                            min_coalition_fuel = total_f
                            best_coalition = {'tugs': [c['id'] for c in combo], 'start': sync_start}
            if best_coalition: break # Found smallest sufficient group

        if best_coalition:
            # Scoring
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            conn_score = task_connectivity[tid] / max(len(uncompleted), 1)
            # Normalize fuel cost: 5000kg is a heuristic scale
            efficiency = max(0, 1.0 - (min_coalition_fuel / 5000.0))
            
            score = (5.0 * urgency) + (3.0 * conn_score) + (2.0 * efficiency)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=best_coalition['tugs'],
                    task_id=tid,
                    start_time=best_coalition['start']
                )

    return best_op, {}
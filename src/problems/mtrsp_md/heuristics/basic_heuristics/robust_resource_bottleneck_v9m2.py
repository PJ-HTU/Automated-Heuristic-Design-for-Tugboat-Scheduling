from src.problems.mtrsp_md.components import *
import math

def robust_resource_bottleneck_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Bottleneck Heuristic (RRAB).
    
    Fixes feasibility issues by implementing strict validation of:
    1. Total cumulative fuel (including the mandatory return trip to home base).
    2. Accurate base capacity tracking for newly dispatched tugboats.
    3. Precise time propagation across task chains.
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

    # 3. Precise Tugboat & Base Status Reconstruction
    # We must calculate the state of each tugboat AFTER its current route
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(1, len(base_caps) + 1)} # 1-indexed for base_capacity access
    
    for k in range(num_tugboats):
        # Base ID in problem is -1, -2... convert to index for capacity
        home_base_val = tug_bases[k] # e.g., -1
        base_idx = abs(home_base_val)
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base_val)
        
        if routes[k]:
            base_usage[base_idx] += 1
            prev_node = str(home_base_val)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                # Service at task
                c_fuel += (task_durations[t_idx] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'base_idx': base_idx, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (earliest deadline) and resource intensity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:40]: # Limited search for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check (only for first-time departure)
            if not tug['in_use'] and base_usage[tug['base_idx']] >= base_caps[tug['base_idx']-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            # C10/C12: Time Window and Propagation
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # C11: Planning Horizon & Return to Home Base
            finish_time = start_time + task_durations[t_idx]
            dest_node = num_tasks + tug['base_idx']
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            return_travel_time = time_matrix[ret_key]
            if finish_time + return_travel_time > horizon: continue
            
            # C14: Total Fuel Capacity (Route + New Task + Return Trip)
            # Fuel for: Travel to task + Service + Return to base
            new_task_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                            (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                            (return_travel_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + new_task_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'dist': time_matrix[travel_key],
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Check C1 & C2: HP and Quantity constraints
        feasible_tugs.sort(key=lambda x: (x['dist'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic (Urgency + Efficiency)
        sync_start = max(max_arr, task_tw_lower[t_idx])
        urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 0.1)
        efficiency = 1.0 / (sum(t['dist'] for t in selected_tugs) + 1.0)
        
        # Penalty for using more vessels than necessary
        vessel_penalty = len(selected_tugs) * 0.5
        
        total_score = (urgency * 10.0) + (efficiency * 5.0) - vessel_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
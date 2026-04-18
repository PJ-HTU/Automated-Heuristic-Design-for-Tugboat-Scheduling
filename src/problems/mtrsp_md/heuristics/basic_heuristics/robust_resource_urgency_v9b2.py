from src.problems.mtrsp_md.components import *
import math

def robust_resource_urgency_v9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource and Urgency Heuristic (RRU).
    
    Fixes feasibility issues by:
    1. Correctly recalculating total fuel (including updated return-to-base leg).
    2. Synchronizing start times across collaborative tugboats and re-verifying all constraints.
    3. Robustly mapping base IDs to capacities.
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

    # 3. Pre-calculate Tugboat States and Base Usage
    # Base IDs are -1, -2, ... Map them to 0, 1, ... for base_caps indexing
    base_usage = {}
    tug_current_states = []
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        base_idx = abs(b_id) - 1
        if b_id not in base_usage:
            base_usage[b_id] = 0
            
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                dist_t = time_matrix.get(travel_key, 0.0)
                c_fuel += dist_t * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_current_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel_so_far': c_fuel,
            'b_id': b_id, 'active': len(routes[k]) > 0
        })

    # 4. Candidate Evaluation
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:min(len(uncompleted), 25)]
    
    best_op = None
    max_score = -float('inf')
    
    for tid in candidates:
        t_idx = tid - 1
        potential_tugs = []
        
        for state in tug_current_states:
            k = state['id']
            b_id = state['b_id']
            base_idx = abs(b_id) - 1
            
            # Constraint: Base Capacity
            if not state['active'] and base_usage[b_id] >= base_caps[base_idx]:
                continue
            
            # Constraint: Reachability & Time Window
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[travel_key]
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Constraint: Return to Base (Feasibility Check)
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            potential_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time,
                'travel_to_task': time_matrix[travel_key],
                'travel_to_base': time_matrix[ret_key],
                'active': state['active'],
                'fuel_so_far': state['fuel_so_far']
            })

        if not potential_tugs: continue
        
        # Sort tugs: Active first, then by earliest arrival
        potential_tugs.sort(key=lambda x: (not x['active'], x['arr']))
        
        selected_tugs = []
        temp_hp = 0.0
        latest_arr = 0.0
        for pt in potential_tugs:
            selected_tugs.append(pt)
            temp_hp += pt['hp']
            latest_arr = max(latest_arr, pt['arr'])
            if temp_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Validate selection
        if temp_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Final feasibility check for all selected tugs at the synchronized start time
        sync_start = max(latest_arr, task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx]: continue
        
        all_feasible = True
        for st in selected_tugs:
            k = st['id']
            # Fuel = Previous Fuel + Travel to Task + Service + New Return Leg
            fuel_needed = st['fuel_so_far'] + \
                          (st['travel_to_task'] * tug_betas[k] * tug_hp[k]) + \
                          (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                          (st['travel_to_base'] * tug_betas[k] * tug_hp[k])
            
            if fuel_needed > tug_fuel_cap[k]:
                all_feasible = False; break
            if sync_start + task_durations[t_idx] + st['travel_to_base'] > horizon:
                all_feasible = False; break
        
        if not all_feasible: continue

        # Scoring Logic
        urgency = 1.0 - ((task_tw_upper[t_idx] - sync_start) / horizon)
        efficiency = 1.0 - (sum(st['travel_to_task'] for st in selected_tugs) / (len(selected_tugs) * 5.0))
        # Prefer using active tugs to save base capacity
        active_ratio = sum(1 for st in selected_tugs if st['active']) / len(selected_tugs)
        
        score = (urgency * 5.0) + (efficiency * 3.0) + (active_ratio * 2.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[st['id'] for st in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
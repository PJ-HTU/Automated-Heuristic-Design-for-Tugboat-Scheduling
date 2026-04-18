from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_balancing_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Balancing (RBB) Heuristic.
    Fixes feasibility issues by implementing strict route simulation for fuel and time checks.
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

    # 3. Pre-calculate Accurate Tugboat States
    # We must calculate total fuel consumed so far and current node/time
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                dist_time = time_matrix.get(travel_key, 0.0)
                c_fuel += dist_time * tug_betas[k] * tug_hp[k]
                
                # Perform task
                t_start = task_start_times.get(tid, 0.0)
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = t_start + task_durations[tid-1]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (earliest deadline first)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_tw_lower[x-1]))
    
    for tid in uncompleted[:15]: # Focused search for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            
            # Constraint C7/C8: Base Capacity Check
            if not tug['is_active']:
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                    continue
            
            # Constraint C12/C13: Time Propagation & Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Constraint C10: Time Window
            actual_start = max(arr_time, task_tw_lower[t_idx])
            if actual_start > task_tw_upper[t_idx]: continue
            
            # Constraint C11: Planning Horizon & Return Path
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = actual_start + task_durations[t_idx]
            total_time_with_return = finish_time + time_matrix[ret_key]
            if total_time_with_return > horizon: continue
            
            # Constraint C14: Strict Fuel Capacity Check
            # Fuel = Current + Travel to task + Service + Return to base
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            fuel_return = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Sort tugs to minimize arrival time (tightness) and maximize HP efficiency
        feasible_tugs.sort(key=lambda x: (max(x['arr'], task_tw_lower[t_idx]), -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            # Constraint C1/C2: Vessel count and HP requirement
            if current_hp >= task_hp_req[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring: Urgency + Efficiency - Base Pressure
        sync_start = max(max_arr, task_tw_lower[t_idx])
        urgency = 100.0 / (task_tw_upper[t_idx] - sync_start + 0.1)
        
        # Efficiency: minimize total travel time incurred
        total_travel = sum(t['travel_time'] for t in selected_tugs)
        efficiency = 50.0 / (total_travel + 1.0)
        
        # Base diversity: slightly prefer bases with more available capacity
        base_pressure = 0.0
        for st in selected_tugs:
            b_idx = abs(st['b_id']) - 1
            base_pressure += (base_usage[st['b_id']] / base_caps[b_idx])

        score = urgency + efficiency - base_pressure
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
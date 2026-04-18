from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_fleet_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Fleet (RBF) Heuristic.
    
    Fixes feasibility issues by implementing a strict 'Return-to-Base' validation
    and precise fuel/time propagation. Prioritizes tasks with limited tugboat 
    options and tight time windows.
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

    # 3. Calculate Accurate Tugboat States
    # We must track exactly how much fuel is used and where the tug ends
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Candidate Evaluation with Strict Feasibility
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by Urgency (Upper TW) to process bottlenecks first
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check (Only if starting a new route)
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # C12/C13: Reachability and Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Add small epsilon for floating point stability
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx] + 1e-6: continue
            
            # C4/C9/C11: Return to Home Base check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            finish_time = early_start + task_durations[t_idx]
            if finish_time + ret_time > horizon + 1e-6: continue
            
            # C14: Fuel Capacity (Total trip: current + travel_to + service + return_to_base)
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k] + 1e-6:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'b_id': tug['b_id'],
                'is_new': not tug['in_use']
            })

        # C1/C2: Check if task requirements can be met
        if not feasible_tugs: continue
        
        # Sort by arrival time to minimize idle/wait
        feasible_tugs.sort(key=lambda x: x['arr'])
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Priority 1: Time Window Tightness
        urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 0.5)
        
        # Priority 2: Resource Efficiency (Minimize travel)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 / (avg_travel + 1.0)
        
        # Priority 3: Base Balancing
        balance_bonus = 0.0
        for st in selected_tugs:
            if st['is_new']:
                # Prefer bases with more remaining capacity
                rem_cap = base_caps[abs(st['b_id'])-1] - base_usage[st['b_id']]
                balance_bonus += (rem_cap / base_caps[abs(st['b_id'])-1])

        score = (urgency * 50.0) + (efficiency * 20.0) + (balance_bonus * 10.0)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
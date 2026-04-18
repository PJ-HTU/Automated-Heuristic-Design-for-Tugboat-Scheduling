from src.problems.mtrsp_md.components import *
import math

def robust_resource_scarcity_v3k8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Scarcity Heuristic (RRS).
    
    This version improves stability by refining the Resource Scarcity Index (RSI),
    implementing a more robust fuel-aware coalition building logic, and 
    balancing base utilization to prevent early-stage bottlenecks.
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

    # 3. Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base_idx = tug_bases[k] # This is -1, -2...
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base_idx)
        
        if routes[k]:
            base_usage[home_base_idx] += 1
            prev = str(home_base_idx)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base_idx, 'hp': tug_hp[k]
        })

    # 4. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Sort candidates by a combination of urgency and requirement intensity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    search_limit = min(len(uncompleted), 25)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if not yet dispatched, check base limit
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (safety)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check (total mission fuel)
            f_task = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_task > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 
                'hp': tug['hp'], 
                'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'efficiency': tug['hp'] / (task_hp_req[t_idx] + 1.0)
            })

        if not feasible_tugs: continue

        # Calculate Resource Scarcity Index (RSI)
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Optimized Coalition Building
        # Weighted sort: Prefer tugs that arrive earlier and have smaller HP (to save large tugs)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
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
        
        # Scoring components
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Bottleneck (RSI): Higher score for tasks with fewer resource options
        bottleneck_score = 15.0 / (rsi + 0.1)
        
        # 2. Urgency: Quadratic penalty for approaching deadline
        time_to_deadline = (task_tw_upper[t_idx] - sync_start) / horizon
        urgency_score = 8.0 * (1.0 - time_to_deadline)**2
        
        # 3. Spatio-Temporal Efficiency
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -4.0 * (avg_travel / (horizon / 4.0))
        
        # 4. Global Resource Conservation: Penalty for over-qualifying HP
        hp_waste = (current_hp - task_hp_req[t_idx]) / (sum(tug_hp)/num_tugboats)
        waste_penalty = 2.0 * hp_waste
        
        # 5. Base Balance
        base_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                load_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                base_penalty += 2.5 * (load_ratio)

        total_score = bottleneck_score + urgency_score + efficiency_score - waste_penalty - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
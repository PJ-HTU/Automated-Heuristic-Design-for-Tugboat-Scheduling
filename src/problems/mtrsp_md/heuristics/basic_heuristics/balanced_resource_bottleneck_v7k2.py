from src.problems.mtrsp_md.components import *
import math

def balanced_resource_bottleneck_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Bottleneck Heuristic (BRB).
    
    Improves stability by normalizing scoring components and refining 
    collaborative coalition building. It addresses performance variance 
    by considering both tugboat availability and base capacity smoothing.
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
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k]
        })

    best_op = None
    max_score = -float('inf')
    
    # 4. Filter and Prioritize Tasks
    # Evaluate a balanced set of tasks: most urgent and most resource-demanding
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:25] # Slightly larger window for stability
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check (Total mission fuel: travel + service + return)
            f_req = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + \
                    (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                    (ret_time * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'cost_efficiency': (time_matrix[travel_key] * tug['beta'] * tug['hp']) / (tug['hp'] + 1.0)
            })

        if not feasible_tugs: continue

        # Scarcity Metric: How many tugs can actually perform this task?
        scarcity_factor = 1.0 / (len(feasible_tugs) + 1.0)
        
        # Build Coalition: Sort by efficiency (cost/hp) and travel time
        feasible_tugs.sort(key=lambda x: (x['travel_time'], x['cost_efficiency']))
        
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
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Components (Normalized 0-1 where possible)
        # 1. Scarcity/Bottleneck (High Priority for tasks with few options)
        score_scarcity = scarcity_factor * 15.0
        
        # 2. Urgency (How much of the time window is left)
        tw_range = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.1
        urgency = 1.0 - ((task_tw_upper[t_idx] - sync_start) / horizon)
        score_urgency = urgency * 8.0
        
        # 3. Spatio-temporal Efficiency (Average travel normalized by horizon)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        score_efficiency = (1.0 - (avg_travel / horizon)) * 5.0
        
        # 4. Base Balancing (Encourage using bases with more remaining capacity)
        base_balance_bonus = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                rem_cap_ratio = (base_caps[b_idx] - base_usage[tug_bases[k_id]]) / base_caps[b_idx]
                base_balance_bonus += rem_cap_ratio * 2.0

        total_score = score_scarcity + score_urgency + score_efficiency + base_balance_bonus
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
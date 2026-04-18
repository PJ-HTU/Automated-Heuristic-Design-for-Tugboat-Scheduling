from src.problems.mtrsp_md.components import *
import math

def enhanced_resource_aware_bottleneck_v7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Enhanced Resource-Aware Bottleneck Heuristic (ERAB).
    
    Improves stability by implementing a Dynamic Resource Scarcity Index (DRSI) 
    and a more robust coalition-building logic. It addresses performance variance 
    by adaptively scaling search windows and refining the spatio-temporal 
    efficiency calculations.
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

    # 3. Comprehensive Tugboat & Base Status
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
                # Fuel: Travel to task + service
                c_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                c_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Adaptive Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort by a blend of deadline and horsepower intensity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Adaptive search window based on instance density
    search_limit = max(min(len(uncompleted), 30), int(num_tasks * 0.2))
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check (only if tugboat hasn't started yet)
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (must return to home base)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            finish_time = start_time + task_durations[t_idx]
            if finish_time + ret_time > horizon: continue
            
            # Fuel check (Total mission fuel)
            f_trip = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                     (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                     (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_trip > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_cost': f_trip - (ret_time * tug_betas[k] * tug['hp']),
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Dynamic Resource Scarcity Index (DRSI)
        total_available_hp = sum(t['hp'] for t in feasible_tugs)
        drsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        if drsi < 1.0: continue # Cannot satisfy HP requirement

        # Coalition Building: Prioritize high HP/travel_time ratio to minimize vessel count
        feasible_tugs.sort(key=lambda x: (x['travel_time'], -x['hp']))
        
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
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Scarcity Score (Higher for tasks with fewer resource options)
        scarcity_score = 15.0 / (drsi + 0.1)
        
        # 2. Urgency Score (Normalized by window width)
        tw_width = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.5
        urgency_score = 8.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / tw_width)
        
        # 3. Spatio-temporal efficiency (Minimize idle + travel)
        total_travel = sum(t['travel_time'] for t in selected_tugs)
        efficiency_score = -3.0 * (total_travel / (len(selected_tugs) * horizon))
        
        # 4. Base Balance & Deployment Penalty
        deployment_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_id = tug_bases[st['id']]
                usage_ratio = base_usage[b_id] / base_caps[abs(b_id)-1]
                deployment_penalty += 2.5 * (usage_ratio + 0.1)

        # 5. Vessel Count Penalty (Encourage using fewer, more powerful tugs)
        vessel_penalty = 1.2 * len(selected_tugs)

        total_score = scarcity_score + urgency_score + efficiency_score - deployment_penalty - vessel_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
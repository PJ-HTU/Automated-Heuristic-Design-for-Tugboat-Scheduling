from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_bottleneck_k7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource-Aware Bottleneck (ARAB) Heuristic.
    
    This heuristic improves stability across diverse instances by:
    1. Calculating dynamic resource scarcity (Spatio-Temporal Density).
    2. Balancing base utilization using a non-linear load factor.
    3. Implementing a robust coalition selection logic that prioritizes 
       tugboats with the least impact on future flexibility.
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

    # 3. Pre-calculate Task Competition (Density)
    # Tasks with overlapping windows and high HP requirements are "bottlenecks"
    task_density = {}
    for t1 in uncompleted:
        overlap_count = 0
        for t2 in uncompleted:
            if t1 == t2: continue
            # Check if time windows overlap
            if max(task_tw_lower[t1-1], task_tw_lower[t2-1]) <= min(task_tw_upper[t1-1], task_tw_upper[t2-1]):
                overlap_count += 1
        task_density[t1] = overlap_count

    # 4. Tugboat Status and Base Load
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
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 5. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted by a mix of urgency and density
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_density[x]))
    search_limit = min(len(candidates), 25)
    
    for tid in candidates[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatial Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (Origin Return constraint)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Efficiency Metric: Travel time per HP
            eff_metric = time_matrix[travel_key] / (tug['hp'] / 1000.0)
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'eff': eff_metric, 'in_use': tug['in_use'], 'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Dynamic Coalition Building
        # Prioritize tugs already in use to save base capacity, then by efficiency
        feasible_tugs.sort(key=lambda x: (not x['in_use'], x['eff'], x['travel_time']))
        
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
        
        # 1. Resource Scarcity (RSI) - How many tugs can reach this task vs requirement
        total_avail_hp = sum(t['hp'] for t in feasible_tugs)
        rsi = total_avail_hp / (task_hp_req[t_idx] + 1)
        bottleneck_score = 15.0 / (rsi + 0.1)
        
        # 2. Urgency - Sigmoid-like focus on closing windows
        slack = (task_tw_upper[t_idx] - sync_start) / horizon
        urgency_score = 8.0 * math.exp(-2.0 * slack)
        
        # 3. Efficiency - Minimize total travel time relative to duration
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 5.0 * (1.0 - (avg_travel / (task_durations[t_idx] + 0.1)))
        
        # 4. Base Load Balancing - Penalize using new tugs from near-capacity bases
        base_penalty = 0.0
        for st in selected_tugs:
            if not st['in_use']:
                b_idx = abs(st['b_id']) - 1
                usage_ratio = base_usage[st['b_id']] / base_caps[b_idx]
                base_penalty += 4.0 * (usage_ratio ** 2)
        
        # 5. Density Score - Prioritize tasks that block fewer others
        density_penalty = 0.5 * task_density[tid]

        total_score = bottleneck_score + urgency_score + efficiency_score - base_penalty - density_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
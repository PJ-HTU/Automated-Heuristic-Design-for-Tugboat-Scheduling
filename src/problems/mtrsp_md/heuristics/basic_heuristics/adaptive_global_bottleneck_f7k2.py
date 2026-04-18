from src.problems.mtrsp_md.components import *
import math

def adaptive_global_bottleneck_f7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Global Bottleneck Heuristic (AGB).
    
    Reduces performance variance by combining global reachability analysis, 
    multi-criteria coalition selection, and fuel-reserve awareness.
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
            'b_id': home_base, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k],
            'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Global Reachability & Bottleneck Analysis
    # Calculate how many tugboats can reach each task to identify "at-risk" tasks
    task_feasibility_count = {}
    for tid in uncompleted:
        count = 0
        t_idx = tid - 1
        for tug in tug_states:
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                arr_time = tug['time'] + time_matrix[travel_key]
                if arr_time <= task_tw_upper[t_idx]:
                    count += 1
        task_feasibility_count[tid] = count

    # 5. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by multiple criteria: Feasibility (bottleneck) first, then Urgency
    uncompleted.sort(key=lambda x: (task_feasibility_count[x], task_tw_upper[x-1]))
    
    # We evaluate more candidates than before but with a more selective coalition logic
    for tid in uncompleted[:30]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Basic Spatio-Temporal Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return Path & Horizon check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_service = task_durations[t_idx] * tug['alpha'] * tug['hp']
            f_travel = time_matrix[travel_key] * tug['beta'] * tug['hp']
            f_return = ret_time * tug['beta'] * tug['hp']
            
            if tug['fuel'] + f_service + f_travel + f_return > tug['fuel_cap']: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_cons': f_service + f_travel,
                'remaining_fuel_ratio': 1.0 - (tug['fuel'] + f_service + f_travel + f_return) / tug['fuel_cap']
            })

        if not feasible_tugs: continue

        # Coalition Building: Try to find the most efficient group
        # Sort by productivity (HP per unit of travel time) and fuel healthy
        feasible_tugs.sort(key=lambda x: (x['travel_time'] / (x['hp'] + 1), -x['remaining_fuel_ratio']))
        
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
        
        # Scoring
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Global Bottleneck Score (Inverse of how many tugs can reach this task)
        # Low feasibility count -> High priority
        bottleneck_score = 50.0 / (task_feasibility_count[tid] + 1.0)
        
        # 2. Urgency Score (Normalized by horizon)
        urgency_score = 20.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Resource Efficiency (HP Waste and Travel)
        hp_waste_ratio = current_hp / (task_hp_req[t_idx] + 1e-6)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 15.0 * (1.0 - (avg_travel / horizon)) - 5.0 * hp_waste_ratio
        
        # 4. Fleet Health (Remaining Fuel)
        avg_fuel_reserve = sum(t['remaining_fuel_ratio'] for t in selected_tugs) / len(selected_tugs)
        health_score = 10.0 * avg_fuel_reserve

        # 5. Base Balance
        base_penalty = 0.0
        for st in selected_tugs:
            if not routes[st['id']]:
                b_idx = abs(tug_bases[st['id']]) - 1
                usage_ratio = base_usage[tug_bases[st['id']]] / base_caps[b_idx]
                base_penalty += 10.0 * (usage_ratio ** 2)

        total_score = bottleneck_score + urgency_score + efficiency_score + health_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
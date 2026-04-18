from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_aware_bottleneck_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource-Aware Bottleneck Heuristic (ARAB).
    
    Improves stability by:
    1. Adjusting scoring weights dynamically based on instance-level resource slack.
    2. Implementing a 'Best-Fit' tugboat selection to preserve high-HP assets.
    3. Integrating return-to-base costs into the decision-making process.
    4. Refining the bottleneck index (RSI) to account for multi-tugboat requirements.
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
    
    # Instance Statistics for Adaptation
    rsi_global = problem_state.get('Resource Slack Index', 1.0)
    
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
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Adaptive Weights based on Global Slack
    # If resources are tight (low RSI), prioritize bottleneck tasks heavily.
    # If resources are loose, prioritize efficiency and fuel.
    w_bottleneck = 15.0 / (rsi_global + 0.1)
    w_urgency = 8.0
    w_efficiency = 4.0 if rsi_global > 1.0 else 2.0
    
    # Sort candidates by a blend of urgency and requirement
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    search_limit = min(len(candidates), 15)
    
    for tid in candidates[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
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
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                    (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'return_time': ret_time,
                'fuel_pct': f_req / tug_fuel_cap[k]
            })

        if not feasible_tugs: continue

        # Bottleneck Index Calculation
        total_available_hp = sum(t['hp'] for t in feasible_tugs)
        rsi_local = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        if rsi_local < 1.0: continue # Cannot satisfy HP

        # Improved Coalition Building: 'Best-Fit' for HP to preserve large tugs
        # Sort by travel time primarily, but among similar times, pick smallest sufficient HP
        feasible_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        # Simple greedy selection from sorted list to meet HP
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring components
        # 1. Bottleneck: High score for tasks with few capable tugboats
        bottleneck_score = w_bottleneck / (rsi_local + 0.5)
        
        # 2. Urgency: Time window pressure
        urgency_score = w_urgency * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Efficiency: Normalized travel + return impact
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        avg_return = sum(t['return_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -w_efficiency * ((avg_travel + 0.5 * avg_return) / horizon)
        
        # 4. Resource Waste: Penalty for over-shooting HP requirement significantly
        hp_waste_penalty = 2.0 * (current_hp / (task_hp_req[t_idx] + 1e-6))
        
        # 5. Base Balance
        base_penalty = 0.0
        for st in selected_tugs:
            if not routes[st['id']]:
                b_idx = abs(tug_bases[st['id']]) - 1
                base_penalty += 4.0 * (base_usage[tug_bases[st['id']]] / base_caps[b_idx])

        total_score = bottleneck_score + urgency_score + efficiency_score - hp_waste_penalty - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
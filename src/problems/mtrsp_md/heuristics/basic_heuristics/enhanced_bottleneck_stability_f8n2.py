from src.problems.mtrsp_md.components import *
import math

def enhanced_bottleneck_stability_f8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Enhanced Bottleneck Stability Heuristic (EBS).
    
    Improves upon RBA by normalizing scoring components and implementing 
    a more robust tugboat selection logic that considers horsepower efficiency.
    Reduces variance by using instance-relative metrics for urgency and efficiency.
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
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by slack (urgency)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    # Calculate instance-wide avg travel for normalization
    avg_instance_travel = horizon / 10.0 # Default fallback

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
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
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'hp_efficiency': tug['hp'] / (task_hp_req[t_idx] + 1.0),
                'fuel_inc': f_req - (ret_time * tug_betas[k] * tug['hp'])
            })

        if not feasible_tugs: continue

        # Resource Scarcity Index (RSI)
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Enhanced Coalition Selection: Balance travel time and HP fit
        # We want small travel time but also want to avoid using a 5000HP tug for a 1000HP task
        feasible_tugs.sort(key=lambda x: (x['travel_time'] * 0.7 + x['hp_efficiency'] * 0.3))
        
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
        
        # --- Normalized Scoring ---
        
        # 1. Bottleneck: How few tugs can do this task?
        bottleneck_score = 15.0 / (rsi + 1.0)
        
        # 2. Urgency: Normalized by task's own window flexibility
        window_width = (task_tw_upper[t_idx] - task_tw_lower[t_idx]) + 0.5
        urgency_score = 8.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / window_width)
        
        # 3. Efficiency: Travel time relative to task duration
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -4.0 * (avg_travel / (task_durations[t_idx] + 0.1))
        
        # 4. Base Utilization & HP Waste
        base_impact = 0.0
        hp_waste = (current_hp - task_hp_req[t_idx]) / (task_hp_req[t_idx] + 1.0)
        
        for st in selected_tugs:
            k_id = st['id']
            if not tug_states[k_id]['in_use']:
                b_idx = abs(tug_states[k_id]['b_id']) - 1
                usage_ratio = base_usage[tug_states[k_id]['b_id']] / base_caps[b_idx]
                base_impact += 2.0 * usage_ratio
        
        total_score = bottleneck_score + urgency_score + efficiency_score - base_impact - (2.0 * hp_waste)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
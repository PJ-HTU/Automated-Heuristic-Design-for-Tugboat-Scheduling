from src.problems.mtrsp_md.components import *
import math

def dynamic_resource_balanced_v4r1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Resource Balanced Heuristic (DRB).
    
    Improves stability by normalizing scoring components based on instance-wide 
    statistics and implementing a power-matching logic to preserve heavy-duty 
    resources. It uses an adaptive search window and refined bottleneck 
    identification to handle varying task densities.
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

    # 2. Instance Statistics for Normalization
    avg_travel = problem_state.get('Base-to-Task Accessibility', horizon * 0.1)
    slack_index = problem_state.get('Resource Slack Index', 1.0)

    # 3. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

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
                # Accumulate fuel and time based on actual route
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

    # 5. Evaluation Logic
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by a combination of urgency and resource intensity
    # Using a composite priority to reduce sensitivity to single-factor sorting
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Adaptive search limit based on task density
    search_limit = min(len(uncompleted), 25)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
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
            
            # Return path and fuel check
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Total fuel consumption calculation
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'efficiency': tug['hp'] / (f_req + 1e-6)
            })

        if not feasible_tugs: continue

        # Resource Slack for this specific task
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        if total_hp_available < task_hp_req[t_idx]: continue
        
        rsi = total_hp_available / (task_hp_req[t_idx] + 1e-6)
        
        # Coalition Building: Power-matching strategy
        # Sort by efficiency but prioritize smaller tugs if they suffice (to save big ones)
        feasible_tugs.sort(key=lambda x: (x['hp'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        # Try to find the smallest set of tugs that meet HP requirement
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring components with normalization
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Normalized Urgency (0 to 1)
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # 2. Normalized Spatio-temporal cost
        avg_travel_cost = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        spatial_efficiency = 1.0 - (avg_travel_cost / (avg_travel * 2 + 1e-6))
        
        # 3. Bottleneck Intensity (Non-linear)
        # Highly critical tasks (low RSI) get exponentially higher scores
        bottleneck_weight = 1.0 / (rsi + 0.1)
        
        # 4. Resource Match Score (Avoid overkill)
        hp_overkill = current_hp / (task_hp_req[t_idx] + 1e-6)
        match_score = 1.0 / (hp_overkill + 0.2)

        # 5. Base Balance
        base_penalty = 0.0
        for st in selected_tugs:
            if not tug_states[st['id']]['in_use']:
                b_idx = abs(tug_states[st['id']]['b_id']) - 1
                load = base_usage[tug_states[st['id']]['b_id']] / base_caps[b_idx]
                base_penalty += 2.0 * (load ** 2)

        # Composite Score Calculation
        total_score = (5.0 * urgency) + (3.0 * spatial_efficiency) + \
                      (4.0 * bottleneck_weight) + (2.0 * match_score) - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math

def adaptive_bottleneck_regret_h4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Bottleneck Regret Heuristic (ABR).
    
    Improves stability by:
    1. Using a dynamic candidate window based on instance size.
    2. Implementing a "Resource-Matching" logic to prevent HP fragmentation.
    3. Incorporating a regret-inspired scoring that considers the difficulty of 
       scheduling a task if the best tugboats are diverted.
    4. Normalizing all scores relative to the current instance statistics.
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
                # Accumulate fuel and time from the actual route
                dist_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(dist_key, 0.0)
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
    
    # Dynamic search window: wider for complex instances
    search_limit = max(15, int(num_tasks * 0.2))
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatio-temporal feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (essential for fuel and horizon)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            total_f = tug['fuel'] + \
                      (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                      (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                      (time_matrix[ret_key] * tug_betas[k] * tug['hp'])
            
            if total_f <= tug_fuel_cap[k] and (start_time + task_durations[t_idx] + time_matrix[ret_key] <= horizon):
                feasible_tugs.append({
                    'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                    'travel': time_matrix[travel_key],
                    'efficiency': (time_matrix[travel_key] + task_durations[t_idx]) / horizon
                })

        if not feasible_tugs: continue

        # 5. Coalition Building with "Smart Fit"
        # Sort tugs by HP (descending) to check RSI, but use Efficiency for selection
        feasible_tugs.sort(key=lambda x: x['hp'], reverse=True)
        total_avail_hp = sum(t['hp'] for t in feasible_tugs)
        rsi = total_avail_hp / (task_hp_req[t_idx] + 1e-6)
        
        if total_avail_hp < task_hp_req[t_idx]: continue

        # Selection: Prefer smaller HP tugs that fit the requirement to save larger ones
        # and prioritize those with early arrival times.
        feasible_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] or len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        if current_hp < task_hp_req[t_idx]: continue
        
        # 6. Robust Scoring
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Component A: Resource Scarcity (RSI) - Higher score for tasks with few options
        # Use log to dampen extreme values
        bottleneck_score = 15.0 / (math.log(rsi + 1.1))
        
        # Component B: Temporal Urgency
        # Normalized by planning horizon to maintain scale across instances
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        urgency_score = 8.0 * (urgency ** 2) 
        
        # Component C: Cost Efficiency
        avg_eff = sum(t['efficiency'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 10.0 * (1.0 - avg_eff)
        
        # Component D: Base Utilization Balance
        base_balance_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                base_balance_penalty += 4.0 * usage_ratio

        total_score = bottleneck_score + urgency_score + efficiency_score - base_balance_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
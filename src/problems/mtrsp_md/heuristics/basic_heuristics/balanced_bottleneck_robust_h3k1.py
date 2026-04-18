from src.problems.mtrsp_md.components import *
import math

def balanced_bottleneck_robust_h3k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Bottleneck Robust Heuristic (BBR).
    
    Improves stability by utilizing a multi-criteria scoring system that balances 
    task urgency, resource scarcity (RSI), and spatio-temporal efficiency.
    It uses adaptive normalization to ensure scores are comparable across 
    different problem scales.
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

    # 3. Pre-calculate Tugboat States and Base Loads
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

    # 4. Adaptive Candidate Selection
    # Combine urgency (deadline) and difficulty (HP) to filter candidates
    def task_priority_key(tid):
        idx = tid - 1
        window = max(0.5, task_tw_upper[idx] - task_tw_lower[idx])
        return (task_tw_upper[idx], -task_hp_req[idx] / window)

    uncompleted.sort(key=task_priority_key)
    # Evaluate at least 15 tasks or 30% of remaining to ensure robustness
    search_limit = max(15, int(len(uncompleted) * 0.3))
    candidates = uncompleted[:search_limit]
    
    best_op = None
    max_score = -float('inf')
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Distance/Time feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_travel = (time_matrix[travel_key] + ret_time) * tug_betas[k] * tug_hp[k]
            if tug['fuel'] + f_service + f_travel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'efficiency': (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) / (tug_hp[k] + 1.0)
            })

        if not feasible_tugs: continue

        # Resource Scarcity Index (RSI)
        total_available_hp = sum(t['hp'] for t in feasible_tugs)
        rsi = total_available_hp / (task_hp_req[t_idx] + 1e-6)
        if total_available_hp < task_hp_req[t_idx]: continue

        # Coalition Building: Prioritize efficiency and min-arrival
        # Sort by a blend of arrival time and fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'] * 0.7 + x['efficiency'] * 0.3))
        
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
        
        # Scoring Logic (Normalized for Stability)
        # 1. Scarcity: Higher score for tasks with fewer resource options
        scarcity_score = 1.0 / (rsi + 0.1)
        
        # 2. Urgency: Remaining window relative to horizon
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # 3. Efficiency: Average travel time overhead
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency = 1.0 - (avg_travel / (horizon / 4.0)) # Normalized by typical max travel
        
        # 4. Base Load Penalty: Quadratic penalty for depleting base resources
        base_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                base_penalty += (usage_ratio ** 2) * 0.5

        # Weighted Sum
        score = (scarcity_score * 4.0) + (urgency * 3.0) + (efficiency * 2.0) - base_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
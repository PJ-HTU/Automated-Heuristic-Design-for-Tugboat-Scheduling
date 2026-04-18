from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_v2_f9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Aware Heuristic (RBAH).
    
    Improvements:
    - Normalized scoring components to handle instance scale variance.
    - Enhanced reachability analysis for better bottleneck identification.
    - Greedy coalition building for more stable collaborative task assignments.
    - Integrated fuel-to-base return verification.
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

    # 3. Pre-calculate Tugboat Status
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel + Service (Note: return fuel is calculated dynamically)
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Global Stats for Normalization
    avg_hp_req = sum(task_hp_req) / num_tasks if num_tasks > 0 else 1.0
    
    # 5. Evaluate Tasks
    candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for ts in tug_states:
            k = ts['id']
            # Base Capacity check
            if not ts['in_use'] and base_usage[ts['b_id']] >= base_caps[abs(ts['b_id']) - 1]:
                continue
            
            # Reachability
            travel_key = f"{ts['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path
            dest_node = num_tasks + abs(ts['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel
            f_travel = time_matrix[travel_key] * tug_betas[k] * ts['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * ts['hp']
            f_return = ret_time * tug_betas[k] * ts['hp']
            
            if ts['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': ts['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'slack': horizon - (start_time + task_durations[t_idx] + ret_time)
            })

        if not feasible_tugs: continue
        
        # Collaborative Logic: Greedy Selection
        # Sort by arrival time then cost efficiency
        feasible_tugs.sort(key=lambda x: (max(x['arr'], task_tw_lower[t_idx]), x['cost']/x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        total_cost = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft['id'])
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            total_cost += ft['cost']
            
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
            # Feasible coalition found
            actual_start = max(max_arr, task_tw_lower[t_idx])
            
            # Normalization components
            urgency = (task_tw_upper[t_idx] - actual_start) / horizon # Lower is more urgent
            rsi = current_hp / task_hp_req[t_idx] if task_hp_req[t_idx] > 0 else 2.0
            
            # Scoring: 
            # 1. Prioritize tasks with low time-window slack (Urgency)
            # 2. Prioritize tasks with fewer available tugboats (Bottleneck)
            # 3. Penalize high fuel consumption relative to task HP
            score = (1.0 - urgency) * 10.0 
            score += (1.0 / (len(feasible_tugs) + 1)) * 15.0
            score -= (total_cost / (current_hp + 1)) * 0.05
            
            # Base usage penalty
            for t_id in selected_tugs:
                if not tug_states[t_id]['in_use']:
                    score -= (base_usage[tug_states[t_id]['b_id']] / base_caps[abs(tug_states[t_id]['b_id'])-1]) * 2.0

            candidates.append({
                'op': AppendTaskOperator(tugboat_ids=selected_tugs, task_id=tid, start_time=actual_start),
                'score': score
            })

    if not candidates:
        return None, {}

    # Select best candidate based on robust score
    best_candidate = max(candidates, key=lambda x: x['score'])
    return best_candidate['op'], {}
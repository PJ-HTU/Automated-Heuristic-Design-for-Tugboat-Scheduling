from src.problems.mtrsp_md.components import *
import math

def dynamic_bottleneck_resilient_v7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Bottleneck Resilient Heuristic (DBR).
    
    Improves stability by adapting scoring weights to instance-specific statistics 
    and utilizing a look-ahead efficiency metric to prevent tugboat stranding.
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
    
    # Extract Instance Statistics for Adaptivity
    tw_tightness = problem_state.get('Time Window Tightness', 0.5)
    resource_slack = problem_state.get('Resource Slack Index', 1.0)
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Tugboat States and Base Usage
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

    # 4. Adaptive Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort by a robust priority index: combination of deadline and HP intensity
    # Using a larger window for stability in dense instances
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:30] 
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Basic Reachability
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
                'ret_time': ret_time,
                'total_leg_fuel': f_req
            })

        if not feasible_tugs: continue

        # Robust Resource Slack (RSI)
        total_hp = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp / (task_hp_req[t_idx] + 1e-6)
        
        # Coalition Building: Prioritize efficiency but ensure HP requirement
        # Sort by: (Is tug already out? -> minimizes new base departures) then efficiency
        feasible_tugs.sort(key=lambda x: (len(routes[x['id']]) == 0, x['travel_time'] + 0.5 * x['ret_time']))
        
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
        
        final_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Logic
        # 1. Bottleneck: RSI weighted by global resource slack
        bottleneck_weight = 12.0 / (resource_slack + 0.1)
        bottleneck_score = bottleneck_weight / (rsi + 0.5)
        
        # 2. Urgency: Adjusted by Time Window Tightness
        urgency_weight = 6.0 * (2.0 - tw_tightness)
        urgency_score = urgency_weight * (1.0 - (task_tw_upper[t_idx] - final_start) / (horizon + 1))
        
        # 3. Efficiency: Normalized by both travel to task and return to base
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        avg_ret = sum(t['ret_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -3.0 * ((avg_travel + 0.3 * avg_ret) / horizon)
        
        # 4. Adaptive Base Penalty
        base_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                base_penalty += 2.5 * (usage_ratio ** 1.5)

        total_score = bottleneck_score + urgency_score + efficiency_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start
            )

    return best_op, {}
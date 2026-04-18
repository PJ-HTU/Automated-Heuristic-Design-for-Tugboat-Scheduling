from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_priority_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Priority (RBP) Heuristic.
    
    This version improves stability by normalizing scoring components and using 
    a greedy coalition builder to handle varying task scales and resource densities.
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

    # 3. Pre-calculate Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -num_tasks-1, -1)}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                c_fuel += time_matrix.get(f"{prev}_{tid}", 0.0) * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    best_op = None
    max_global_score = -float('inf')
    
    # Process tasks; we sort but check more than the original to avoid local optima
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_pool = []
        total_available_hp = 0.0
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k]: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'ret_cost': f_return,
                'b_id': tug['b_id']
            })
            total_available_hp += tug['hp']

        if not feasible_pool: continue

        # Greedy Coalition Builder (more robust than combinations)
        # Sort by cost efficiency: Fuel per unit of HP
        feasible_pool.sort(key=lambda x: x['cost'] / (x['hp'] + 0.1))
        
        current_hp = 0.0
        selected_tugs = []
        sync_start = task_tw_lower[t_idx]
        
        for cand in feasible_pool:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            if current_hp >= task_hp_req[t_idx]: break
            
            selected_tugs.append(cand)
            current_hp += cand['hp']
            sync_start = max(sync_start, cand['arr'])

        if current_hp < task_hp_req[t_idx]: continue

        # Re-verify sync_start for all selected tugs against horizon
        if any(sync_start + task_durations[t_idx] + time_matrix[f"{tid}_{num_tasks+abs(c['b_id'])}"] > horizon for c in selected_tugs):
            continue

        # Normalized Scoring Components
        # 1. Bottleneck Factor: HP Demand / Total Reachable HP
        bottleneck = task_hp_req[t_idx] / (total_available_hp + 1.0)
        
        # 2. Urgency: How close to the deadline
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        
        # 3. Efficiency: Fuel cost relative to task requirement
        total_coalition_cost = sum(c['cost'] for c in selected_tugs)
        efficiency = 1.0 / (1.0 + (total_coalition_cost / (task_hp_req[t_idx] + 1.0) * 0.01))
        
        # 4. Base Load Balancing
        base_pressure = 0.0
        for c in selected_tugs:
            if not tug_states[c['id']]['in_use']:
                base_pressure += base_usage[c['b_id']] / base_caps[abs(c['b_id'])-1]
        base_penalty = base_pressure / len(selected_tugs) if selected_tugs else 0

        # Composite Score with balanced weights
        score = (10.0 * bottleneck) + (6.0 * urgency) + (4.0 * efficiency) - (2.0 * base_penalty)
        
        # Tie-breaking with tiny random or tiny index-based factor for stability
        score += (num_tasks - tid) * 0.0001 

        if score > max_global_score:
            max_global_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[c['id'] for c in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_matching_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Matching (RBM) Heuristic.
    
    Improves stability by using normalized scoring, adaptive tugboat selection, 
    and comprehensive fuel-path validation.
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
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(b_id)
            for tid in routes[k]:
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            # Add current return fuel to track total consumption correctly
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{prev}_{dest_node}"
            c_fuel += time_matrix.get(ret_key, 0.0) * tug_betas[k] * tug_hp[k]
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'b_idx': b_idx, 'hp': tug_hp[k]
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted by deadline to focus search
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:20]: # Slightly larger search for stability
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if len(routes[k]) == 0 and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # Fuel Calculation: New total = (Current - Old Return) + New Travel + Service + New Return
            old_ret_time = 0.0
            if routes[k]:
                old_ret_time = time_matrix.get(f"{tug['node']}_{dest_node}", 0.0)
            
            f_delta = (time_matrix[travel_key] * tug_betas[k] * tug['hp'] + 
                       task_durations[t_idx] * tug_alphas[k] * tug['hp'] +
                       time_matrix[ret_key] * tug_betas[k] * tug['hp'] -
                       old_ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_delta > tug_fuel_cap[k]: continue
            if start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 'f_delta': f_delta,
                'efficiency': (f_delta / tug['hp']) if tug['hp'] > 0 else 0
            })

        if not feasible_tugs: continue
        
        # Adaptive Coalition Building: Sort by efficiency and horsepower
        feasible_tugs.sort(key=lambda x: x['efficiency'])
        
        coalition = []
        current_hp = 0.0
        latest_arr = 0.0
        
        for ft in feasible_tugs:
            if len(coalition) >= task_max_vessels[t_idx]: break
            coalition.append(ft)
            current_hp += ft['hp']
            latest_arr = max(latest_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # 5. Scoring Logic (Normalized)
        start_time = max(latest_arr, task_tw_lower[t_idx])
        
        # Urgency: 0 (flexible) to 1 (critical)
        urgency = 1.0 - (task_tw_upper[t_idx] - start_time) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.01)
        urgency = max(0, min(1, urgency))
        
        # Bottleneck: How many tugs could have done this?
        bottleneck = 1.0 / (len(feasible_tugs) + 0.5)
        
        # Efficiency: Total fuel delta
        total_f_delta = sum(c['f_delta'] for c in coalition)
        efficiency_score = 1.0 / (total_f_delta + 1.0)
        
        # Base Load Penalty
        base_load_penalty = 0.0
        for c in coalition:
            k = c['id']
            if not routes[k]:
                b_idx = tug_states[k]['b_idx']
                base_load_penalty += (base_usage[b_idx] + 1) / base_caps[b_idx]
        
        # Final weighted score with better balance
        # Higher weight on urgency and bottleneck for stability across tight instances
        score = (10.0 * urgency) + (15.0 * bottleneck) + (5.0 * efficiency_score) - (2.0 * base_load_penalty)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[c['id'] for c in coalition],
                task_id=tid,
                start_time=start_time
            )

    return best_op, {}
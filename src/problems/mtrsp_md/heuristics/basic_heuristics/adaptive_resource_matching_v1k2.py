from src.problems.mtrsp_md.components import *
import math

def adaptive_resource_matching_v1k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Resource Matching (ARM) Heuristic.
    
    Improves stability by implementing a best-fit resource allocation strategy
    and dynamic scoring that adapts to the specific instance's temporal tightness
    and base capacity constraints.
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

    # 3. Enhanced Tugboat State Tracking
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
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 4. Evaluation with Instance-Aware Priority
    best_op = None
    max_score = -float('inf')
    
    # Dynamic search limit based on instance size
    search_limit = max(15, int(num_tasks * 0.2))
    # Sort by a blend of urgency and resource intensity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['is_active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Spatial reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (must always be able to get home)
            dest_node = str(num_tasks + abs(tug['b_id']))
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Strict Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'is_new': not tug['is_active'],
                'base_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Collaborative Selection: Best-Fit (Minimize HP waste)
        # Sort by HP descending to meet requirement with fewer vessels, 
        # then by travel time to maintain efficiency.
        feasible_tugs.sort(key=lambda x: (x['hp'], -x['travel_time']), reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        # Greedy Best-Fit approach
        temp_feasible = feasible_tugs[:]
        while current_hp < task_hp_req[t_idx] and len(selected_tugs) < task_max_vessels[t_idx] and temp_feasible:
            # Find tug that brings us closest to requirement without excessive waste
            needed = task_hp_req[t_idx] - current_hp
            # Pick smallest tug that is >= needed, or the largest available if none are >= needed
            best_fit_idx = -1
            min_waste = float('inf')
            
            for i, ft in enumerate(temp_feasible):
                waste = ft['hp'] - needed
                if 0 <= waste < min_waste:
                    min_waste = waste
                    best_fit_idx = i
            
            if best_fit_idx == -1: # No tug >= needed, take the largest one left
                best_fit_idx = 0
                
            pick = temp_feasible.pop(best_fit_idx)
            selected_tugs.append(pick)
            current_hp += pick['hp']
            max_arr = max(max_arr, pick['arr'])
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Resource Scarcity (RSI-like)
        total_available_hp = sum(t['hp'] for t in feasible_tugs)
        rsi_score = 15.0 * (task_hp_req[t_idx] / (total_available_hp + 1.0))
        
        # 2. Normalized Urgency
        # Higher score if the task is closer to its deadline
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / (horizon + 1e-6)
        urgency_score = 8.0 * max(0, urgency)
        
        # 3. Spartial Efficiency (Average Travel Time)
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -5.0 * (avg_travel / (horizon / 2.0))
        
        # 4. Base Preservation Penalty
        # Penalize using a new tugboat from a base that is nearly full
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_idx = abs(st['base_id']) - 1
                usage_ratio = base_usage[st['base_id']] / base_caps[b_idx]
                base_penalty += 4.0 * (usage_ratio ** 2)

        total_score = rsi_score + urgency_score + efficiency_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=float(sync_start)
            )

    return best_op, {}
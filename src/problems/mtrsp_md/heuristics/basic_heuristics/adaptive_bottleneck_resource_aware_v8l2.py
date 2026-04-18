from src.problems.mtrsp_md.components import *
import math

def adaptive_bottleneck_resource_aware_v8l2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Adaptive Bottleneck and Resource-Aware Heuristic (ABRA).
    
    Reduces performance variance by:
    1. Evaluating tasks based on a dynamic feasibility scarcity index.
    2. Implementing a 'Best-Fit' horsepower assignment to preserve large tugboats.
    3. Balancing spatial efficiency with base capacity protection using non-linear penalties.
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
            'b_id': home_base, 'hp': tug_hp[k]
        })

    # 4. Pre-process Feasibility to find true bottlenecks
    task_candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_for_task = []
        for tug in tug_states:
            k = tug['id']
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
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
            
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_inc': f_req - (ret_time * tug_betas[k] * tug['hp'])
            })
        
        if feasible_for_task:
            task_candidates.append((tid, feasible_for_task))

    if not task_candidates:
        return None, {}

    # Sort tasks by a combination of urgency and scarcity (number of feasible tugs)
    # This prevents the algorithm from ignoring tasks that are hard to satisfy
    task_candidates.sort(key=lambda x: (len(x[1]), task_tw_upper[x[0]-1]))

    best_op = None
    max_score = -float('inf')
    
    # Evaluate top candidates (broader search than original for stability)
    for tid, feasible_tugs in task_candidates[:30]:
        t_idx = tid - 1
        
        # Best-Fit HP Strategy: Sort by HP ascending to use smallest sufficient tugs
        # then by travel time to maintain efficiency
        feasible_tugs.sort(key=lambda x: (x['hp'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        # Build coalition
        temp_feasible = sorted(feasible_tugs, key=lambda x: x['travel_time'])
        for ft in temp_feasible:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Logic
        # 1. Scarcity Score: Higher priority for tasks with fewer options
        scarcity_score = 20.0 / (len(feasible_tugs) + 1)
        
        # 2. HP Efficiency: Penalty for over-shooting HP requirement
        hp_overage_ratio = current_hp / (task_hp_req[t_idx] + 1e-6)
        hp_score = -2.0 * hp_overage_ratio
        
        # 3. Urgency: Normalized by remaining horizon
        urgency_score = 8.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 4. Travel Efficiency
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -4.0 * (avg_travel / (horizon / 2 + 1e-6))
        
        # 5. Base Balance: Non-linear penalty for using crowded bases
        base_penalty = 0.0
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                base_penalty += 5.0 * (usage_ratio ** 3)

        total_score = scarcity_score + hp_score + urgency_score + efficiency_score - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
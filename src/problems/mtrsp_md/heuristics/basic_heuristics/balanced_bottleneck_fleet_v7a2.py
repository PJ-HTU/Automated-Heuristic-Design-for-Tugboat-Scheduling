from src.problems.mtrsp_md.components import *
import math

def balanced_bottleneck_fleet_v7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Bottleneck Fleet Heuristic (BBF).
    
    Improves stability by combining global competition analysis with a multi-criteria
    scoring function. It balances task urgency, resource scarcity (RSI), and 
    temporal flexibility to ensure consistent performance across diverse port layouts.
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

    # 3. Calculate Global Tugboat States and Base Load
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

    # 4. Global Scarcity Analysis (Pre-sort to improve stability)
    # Estimate how many tugboats can physically reach each task
    task_scarcity = {}
    for tid in uncompleted:
        count = 0
        t_idx = tid - 1
        for tug in tug_states:
            if tug['hp'] >= task_hp_req[t_idx] / task_max_vessels[t_idx]:
                count += 1
        task_scarcity[tid] = count

    # 5. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort by urgency and scarcity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_scarcity[x]))
    search_limit = min(len(uncompleted), 15)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability Logic
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path and fuel
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_total': f_req,
                'b_id': tug['b_id'],
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Coalition Strategy: Balanced Efficiency
        # Sort by arrival time primarily, then by fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], x['travel_time']))
        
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
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Scarcity/Bottleneck (Relative to the whole problem)
        # Low task_scarcity means fewer tugs can do this task
        bottleneck_score = 20.0 / (task_scarcity[tid] + 1.0)
        
        # 2. Urgency (Time Window Pressure)
        tw_range = task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1
        urgency = (task_tw_upper[t_idx] - sync_start) / tw_range
        urgency_score = 8.0 * (1.0 - urgency)
        
        # 3. Resource Efficiency (Travel time per HP delivered)
        total_travel = sum(t['travel_time'] for t in selected_tugs)
        efficiency_score = -3.0 * (total_travel / (horizon * len(selected_tugs)))
        
        # 4. Base Load Balance
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                usage_ratio = base_usage[st['b_id']] / base_caps[abs(st['b_id'])-1]
                base_penalty += 4.0 * (usage_ratio ** 1.5)

        # 5. Temporal Slack Consumption
        # Penalty for starting late in the window if it's not necessary
        slack_penalty = 2.0 * (max(0, sync_start - task_tw_lower[t_idx]) / horizon)

        total_score = bottleneck_score + urgency_score + efficiency_score - base_penalty - slack_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
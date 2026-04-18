from src.problems.mtrsp_md.components import *
import math

def balanced_resource_bottleneck_h4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Bottleneck Heuristic.
    
    Improves stability by refining the Resource Slack Index (RSI) to account for 
    global fleet reachability and implementing a more robust coalition selection 
    logic that balances spatio-temporal efficiency with base capacity preservation.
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

    # 3. Compute Tugboat Status and Base Usage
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

    # 4. Evaluation Loop
    best_op = None
    max_score = -float('inf')
    
    # Heuristic: Sort by tighter time windows and higher HP requirements
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted:
        t_idx = tid - 1
        potential_tugs = []
        
        # Calculate reachability and resource scarcity for this task
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['is_active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            if early_start > task_tw_upper[t_idx]: continue
            
            # Return path check (crucial for long-term feasibility)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            potential_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time,
                'travel_time': time_matrix[travel_key],
                'fuel_inc': f_req,
                'is_new': not tug['is_active']
            })

        if not potential_tugs: continue

        # Scarcity Metric: How many tugs can actually do this?
        scarcity_factor = 1.0 / (len(potential_tugs) + 1)
        
        # Coalition Building: Try to satisfy HP req while minimizing "waste"
        # Sort by: (Is active? (prefer existing), Travel Time, HP efficiency)
        potential_tugs.sort(key=lambda x: (x['is_new'], x['travel_time'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for pt in potential_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(pt)
            current_hp += pt['hp']
            max_arr = max(max_arr, pt['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # 1. Scarcity & Bottleneck
        # High score if few tugboats can reach this task
        bottleneck_score = 50.0 * scarcity_factor
        
        # 2. Urgency
        # Normalized by horizon to stay stable across instances
        urgency_score = 15.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Efficiency
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 10.0 * (1.0 - (avg_travel / horizon))
        
        # 4. Resource Waste Penalty (HP Overkill)
        hp_overkill = (current_hp - task_hp_req[t_idx]) / (task_hp_req[t_idx] + 1)
        overkill_penalty = 5.0 * hp_overkill
        
        # 5. Base Preservation (Progressive Penalty)
        # Becomes more protective of base capacity as more tasks are completed
        completion_rate = (num_tasks - len(uncompleted)) / num_tasks
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_idx = abs(tug_bases[st['id']]) - 1
                usage_ratio = base_usage[tug_bases[st['id']]] / base_caps[b_idx]
                base_penalty += 8.0 * usage_ratio * (1.0 - completion_rate)

        total_score = bottleneck_score + urgency_score + efficiency_score - overkill_penalty - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
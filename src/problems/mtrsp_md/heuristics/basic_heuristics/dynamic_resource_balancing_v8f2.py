from src.problems.mtrsp_md.components import *
import math

def dynamic_resource_balancing_v8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Resource Balancing (DRB) Heuristic.
    
    Reduces performance variance by using normalized scoring components and 
    a power-matching logic that preserves high-capacity tugboats for demanding tasks.
    It identifies bottleneck tasks using a combination of time-window pressure 
    and tugboat availability.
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

    # 3. Calculate Tugboat and Base Status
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

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort primarily by urgency (deadline)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    # Evaluate a robust window of candidates
    search_limit = min(len(uncompleted), 15)
    candidates = uncompleted[:search_limit]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (Must always be able to get home)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check (Round trip)
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_leg': (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            })

        if not feasible_tugs: continue

        # Resource Scarcity Metric: How many tugboats can handle this task?
        # A task is a bottleneck if few tugboats are feasible.
        scarcity_factor = 1.0 - (len(feasible_tugs) / num_tugboats)
        
        # Sort tugboats by "Fit Efficiency": 
        # Prefer smaller tugs that satisfy HP to save larger ones for bigger tasks.
        # Also consider travel time.
        feasible_tugs.sort(key=lambda x: (x['hp'], x['travel_time']))
        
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
        
        # Calculate Final Solution Attributes
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Normalized Scoring (0-1 range for components where possible)
        # 1. Urgency: How much of the time window is left?
        time_slack = (task_tw_upper[t_idx] - sync_start) / horizon
        urgency_score = 1.0 - max(0, time_slack)
        
        # 2. Scarcity: Prioritize tasks with fewer options
        bottleneck_score = scarcity_factor
        
        # 3. Efficiency: Normalized travel time
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 1.0 - (avg_travel / horizon)
        
        # 4. Resource Matching: Did we over-allocate HP?
        hp_overage_ratio = current_hp / task_hp_req[t_idx]
        matching_score = 1.0 / hp_overage_ratio
        
        # Weighted Aggregation
        # Weights are balanced to prioritize completing tasks (Urgency/Bottleneck)
        # while being efficient (Efficiency/Matching).
        total_score = (4.0 * urgency_score) + (3.0 * bottleneck_score) + \
                      (2.0 * efficiency_score) + (1.0 * matching_score)
        
        # Base usage penalty to prevent early saturation of one base
        for st in selected_tugs:
            k_id = st['id']
            if not routes[k_id]:
                b_idx = abs(tug_bases[k_id]) - 1
                usage_ratio = base_usage[tug_bases[k_id]] / base_caps[b_idx]
                total_score -= (2.0 * usage_ratio)

        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
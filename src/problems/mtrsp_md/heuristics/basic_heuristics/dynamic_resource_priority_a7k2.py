from src.problems.mtrsp_md.components import *
import math

def dynamic_resource_priority_a7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dynamic Resource Priority (DRP) Heuristic.
    
    Reduces performance variance by using normalized resource fit scores, 
    fuel-aware look-ahead, and adaptive weighting based on the current 
    solution's completion progress.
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
    
    # Instance Statistics for adaptive weighting
    completion_rate = problem_state.get('Task Completion Rate', 0.5)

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
            'b_id': home_base, 'hp': tug_hp[k], 'is_dispatched': bool(routes[k])
        })

    # 4. Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Adaptive search window: look deeper if few tasks are completed
    search_depth = max(15, int(num_tasks * 0.2))
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    candidates = uncompleted[:search_depth]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['is_dispatched'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (Safety)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon: continue
            
            # Fuel check
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_return = ret_time * tug_betas[k] * tug['hp']
            
            total_projected_fuel = tug['fuel'] + f_service + f_travel + f_return
            if total_projected_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_safety': (tug_fuel_cap[k] - total_projected_fuel) / tug_fuel_cap[k],
                'is_new': not tug['is_dispatched'],
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Collaborative Selection with Resource Fit
        # Prefer tugs that minimize wasted HP and travel time
        target_hp = task_hp_req[t_idx]
        feasible_tugs.sort(key=lambda x: (x['travel_time'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= target_hp: break
            
        if current_hp < target_hp: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Logic
        # 1. Resource Slack Index (RSI) - Priority to rare resources
        rsi = (sum(t['hp'] for t in feasible_tugs)) / (target_hp + 1e-6)
        bottleneck_score = 15.0 / (rsi + 0.1)
        
        # 2. Adaptive Urgency (Higher weight if completion rate is low)
        urgency_weight = 8.0 * (1.1 - completion_rate)
        urgency_score = urgency_weight * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Spatial Efficiency
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = -4.0 * (avg_travel / (horizon / 4.0))
        
        # 4. Resource Fit Score (Avoid using 5000kW tug for 500kW task)
        fit_score = -2.0 * (current_hp / (target_hp + 1e-6))
        
        # 5. Base and Fuel Penalties
        base_penalty = 0.0
        fuel_safety_score = sum(t['fuel_safety'] for t in selected_tugs) / len(selected_tugs)
        
        for st in selected_tugs:
            if st['is_new']:
                load = base_usage[st['b_id']] / base_caps[abs(st['b_id'])-1]
                base_penalty += 2.5 * (load ** 2)

        total_score = bottleneck_score + urgency_score + efficiency_score + fit_score + (fuel_safety_score * 3.0) - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
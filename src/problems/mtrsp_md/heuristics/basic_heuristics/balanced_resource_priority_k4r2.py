from src.problems.mtrsp_md.components import *
import math

def balanced_resource_priority_k4r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Resource Priority (BRP) Heuristic.
    
    Reduces performance variance by employing a multi-criteria scoring function 
    that adaptively balances task urgency, resource scarcity (RSI), and 
    fuel-efficient coalition building.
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

    # 4. Adaptive Parameter Tuning based on Instance Statistics
    completion_rate = len(task_tugboats) / num_tasks
    # RSI weight increases as the solution fills up and resources become scarce
    rsi_weight = 8.0 + (completion_rate * 4.0)
    # Urgency weight is high to ensure we don't miss windows
    urgency_weight = 6.0

    # 5. Evaluation Phase
    best_op = None
    max_score = -float('inf')
    
    # Evaluate all uncompleted tasks to ensure robustness across different distributions
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check for new departures
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability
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
            travel_fuel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            return_fuel = ret_time * tug_betas[k] * tug['hp']
            total_trip_fuel = travel_fuel + service_fuel + return_fuel
            
            if tug['fuel'] + total_trip_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'trip_fuel': total_trip_fuel,
                'is_new': (not routes[k])
            })

        if not feasible_tugs: continue

        # Resource Scarcity Index (RSI)
        total_hp_avail = sum(t['hp'] for t in feasible_tugs)
        rsi = total_hp_avail / (task_hp_req[t_idx] + 0.1)
        
        # Coalition Building: Prioritize "Best-Fit" to save high HP for large tasks
        # Sort by travel time and then by HP (preferring smaller tugs if they meet HP req)
        feasible_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        total_fuel_cost = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            total_fuel_cost += ft['trip_fuel']
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Final feasibility for the coalition
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring Components
        # 1. Bottleneck: Tasks with fewer resource options get higher priority
        bottleneck_score = rsi_weight / (rsi + 0.2)
        
        # 2. Urgency: Normalized by planning horizon
        slack = task_tw_upper[t_idx] - sync_start
        urgency_score = urgency_weight * (1.0 - (slack / horizon))
        
        # 3. Efficiency: Fuel and Travel
        # We want to minimize fuel per unit of HP-requirement satisfied
        fuel_efficiency = -1.5 * (total_fuel_cost / (task_hp_req[t_idx] + 1.0)) / 100.0
        time_efficiency = -2.0 * (sync_start / horizon)
        
        # 4. Base Load Balancing
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_idx = abs(tug_bases[st['id']]) - 1
                usage_ratio = base_usage[tug_bases[st['id']]] / base_caps[b_idx]
                base_penalty += 2.5 * (usage_ratio ** 1.5)

        total_score = bottleneck_score + urgency_score + fuel_efficiency + time_efficiency - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
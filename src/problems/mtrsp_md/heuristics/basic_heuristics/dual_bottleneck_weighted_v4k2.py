from src.problems.mtrsp_md.components import *
import math

def dual_bottleneck_weighted_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Dual-Bottleneck Weighted Heuristic (DBW).
    
    Reduces performance variance by adaptively balancing task urgency and resource 
    scarcity based on global instance statistics. It uses a 'Least-Waste' tugboat 
    selection logic to preserve high-horsepower vessels for demanding tasks.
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

    # 2. Global Instance Context for Adaptation
    # Resource Slack Index (RSI) helps decide if we should worry more about HP or Time
    rsi_global = problem_state.get('Resource Slack Index', 1.0)
    # Adjust weights: if RSI is low, prioritize bottleneck tasks; if high, prioritize efficiency
    bottleneck_weight = 15.0 if rsi_global < 1.0 else 8.0
    efficiency_weight = 2.0 if rsi_global < 1.0 else 5.0

    # 3. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 4. Tugboat Status and Base Load
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 5. Evaluation with Adaptive Scoring
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by a combination of urgency and requirement complexity
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:min(len(uncompleted), 25)]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check
            if not tug['is_active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # Return path check (Safety constraint)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            total_time_needed = start_time + task_durations[t_idx] + ret_time
            if total_time_needed > horizon: continue
            
            # Fuel check
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_return_safety = ret_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_service + f_travel + f_return_safety > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_leg': f_service + f_travel,
                'is_active': tug['is_active']
            })

        if not feasible_tugs: continue

        # Resource Slack for this specific task
        total_hp_avail = sum(t['hp'] for t in feasible_tugs)
        if total_hp_avail < task_hp_req[t_idx]: continue
        
        task_rsi = total_hp_avail / (task_hp_req[t_idx] + 1e-6)
        
        # 'Least-Waste' Coalition Building: Sort by efficiency and HP fit
        # We want to use small tugs for small tasks and save big tugs
        feasible_tugs.sort(key=lambda x: (x['travel_time'] / horizon, x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: 
                # If we haven't met HP yet, try replacing the smallest with a larger one
                if current_hp < task_hp_req[t_idx]:
                    # Find a tug in feasible_tugs not yet selected that is larger than the smallest selected
                    remaining = [t for t in feasible_tugs if t not in selected_tugs]
                    if remaining:
                        best_replacement = max(remaining, key=lambda x: x['hp'])
                        # This is a simple swap logic to avoid over-complicating
                        if best_replacement['hp'] > selected_tugs[-1]['hp']:
                            current_hp -= selected_tugs[-1]['hp']
                            selected_tugs.pop()
                            selected_tugs.append(best_replacement)
                            current_hp += best_replacement['hp']
                            max_arr = max([t['arr'] for t in selected_tugs])
                break
            
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx]: break
            
        if current_hp < task_hp_req[t_idx]: continue
        
        # Final feasibility
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # --- Scoring Logic ---
        # 1. Bottleneck: Inversely proportional to local slack
        s_bottleneck = bottleneck_weight / (task_rsi + 0.1)
        
        # 2. Urgency: Normalized time remaining
        s_urgency = 10.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        
        # 3. Efficiency: Penalize excessive travel and idle time
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        s_efficiency = -efficiency_weight * (avg_travel / horizon)
        
        # 4. Resource Matching: Penalize using way more HP than needed
        hp_waste_ratio = current_hp / (task_hp_req[t_idx] + 1e-6)
        s_matching = -2.0 * hp_waste_ratio
        
        # 5. Base Balance: Penalize using bases nearing capacity
        s_base = 0.0
        for st in selected_tugs:
            if not st['is_active']:
                b_idx = abs(tug_bases[st['id']]) - 1
                usage_ratio = base_usage[tug_bases[st['id']]] / base_caps[b_idx]
                s_base -= 4.0 * (usage_ratio ** 2)

        total_score = s_bottleneck + s_urgency + s_efficiency + s_matching + s_base
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
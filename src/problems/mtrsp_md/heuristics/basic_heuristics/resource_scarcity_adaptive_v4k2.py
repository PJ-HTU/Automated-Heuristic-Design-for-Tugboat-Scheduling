from src.problems.mtrsp_md.components import *
import math

def resource_scarcity_adaptive_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Resource Scarcity & Regret-Based Adaptive Heuristic (RSRA).
    
    Improves stability by evaluating global resource scarcity and task-tugboat 
    compatibility. It minimizes 'opportunity cost' by prioritizing tasks that 
    have few viable service options while optimizing for spatio-temporal flow.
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
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Global Compatibility Matrix (for Regret/Scarcity logic)
    # Count how many tugboats can reach each task to identify bottlenecks
    task_reachability = {}
    for tid in uncompleted:
        t_idx = tid - 1
        reachable_count = 0
        for tug in tug_states:
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                arr_time = tug['time'] + time_matrix[travel_key]
                if arr_time <= task_tw_upper[t_idx]:
                    reachable_count += 1
        task_reachability[tid] = reachable_count

    # 5. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort candidates by a mix of urgency and reachability (bottleneck tasks first)
    uncompleted.sort(key=lambda x: (task_reachability[x], task_tw_upper[x-1]))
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
            f_req = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                    (task_durations[t_idx] * tug_alphas[k] * tug['hp']) + \
                    (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k]: continue
            
            # Calculate a "Fit" score for this tugboat
            # Prefer tugs with HP close to what's needed or smaller efficient tugs
            hp_efficiency = 1.0 / (1.0 + abs(tug['hp'] - task_hp_req[t_idx]/max(1, task_max_vessels[t_idx])))
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_inc': f_req,
                'hp_eff': hp_efficiency
            })

        if not feasible_tugs: continue

        # Build Coalition: Multi-objective sort
        # 1. Travel time (Primary) 2. HP Efficiency (Don't waste big tugs)
        feasible_tugs.sort(key=lambda x: (x['travel_time'], -x['hp_eff']))
        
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
        
        # A: Scarcity Score (Higher if few tugs can reach this task)
        scarcity_score = 20.0 / (task_reachability[tid] + 0.5)
        
        # B: Urgency Score (Non-linear)
        time_slack = (task_tw_upper[t_idx] - sync_start) / horizon
        urgency_score = 10.0 * math.exp(-2.0 * time_slack)
        
        # C: Efficiency Score
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency_score = 5.0 * (1.0 - (avg_travel / (horizon/2)))
        
        # D: HP Waste Penalty
        hp_waste = (current_hp - task_hp_req[t_idx]) / (task_hp_req[t_idx] + 1.0)
        waste_penalty = 2.0 * hp_waste
        
        # E: Base Load Balance
        base_penalty = 0.0
        for st in selected_tugs:
            if not tug_states[st['id']]['in_use']:
                b_idx = abs(tug_states[st['id']]['b_id']) - 1
                load_ratio = base_usage[tug_states[st['id']]['b_id']] / base_caps[b_idx]
                base_penalty += 4.0 * (load_ratio ** 2)

        total_score = scarcity_score + urgency_score + efficiency_score - waste_penalty - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
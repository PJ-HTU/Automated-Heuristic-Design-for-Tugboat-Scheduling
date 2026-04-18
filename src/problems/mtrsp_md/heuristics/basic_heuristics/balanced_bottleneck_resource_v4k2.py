from src.problems.mtrsp_md.components import *
import math

def balanced_bottleneck_resource_v4k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Balanced Bottleneck Resource Heuristic (BBR).
    
    Improves stability by implementing a normalized scoring system, rigorous 
    fuel-to-base path validation, and a resource-aware tugboat selection strategy.
    Designed to be consistent across varying task densities and base configurations.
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

    # 3. Calculate Tugboat States and Current Base Loads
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
                # Serve task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates with Robust Scoring
    best_op = None
    max_score = -float('inf')
    
    # Sort for urgency but keep a wider window for search stability
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    candidates = uncompleted[:min(len(uncompleted), 25)]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: Only if tug is starting its first task
            if not tug['in_use'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # 1. Temporal Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]: continue
            
            # 2. Return Path & Horizon Feasibility
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            finish_time = start_time + task_durations[t_idx]
            if finish_time + ret_time > horizon: continue
            
            # 3. Fuel Feasibility (Precise check including return leg)
            leg_fuel = (time_matrix[travel_key] * tug_betas[k] * tug['hp']) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug['hp'])
            return_fuel = (ret_time * tug_betas[k] * tug['hp'])
            
            if tug['fuel'] + leg_fuel + return_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_cost': leg_fuel,
                'b_id': tug['b_id'],
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Calculate Resource Scarcity Index (RSI) for this task
        total_available_hp = sum(t['hp'] for t in feasible_tugs)
        if total_available_hp < task_hp_req[t_idx]: continue
        
        # Tugboat Selection: Multi-criteria (Efficiency + HP contribution)
        # We prefer tugboats that are already out or come from less busy bases
        feasible_tugs.sort(key=lambda x: (
            x['travel_time'] / horizon, 
            x['fuel_cost'] / (x['hp'] + 1),
            base_usage[x['b_id']] if x['is_new'] else -1
        ))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
                
        if current_hp < task_hp_req[t_idx]: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # --- Normalized Scoring Logic for Stability ---
        
        # A. Urgency (0 to 1): 1 is most urgent (deadline is now)
        urgency = 1.0 - ((task_tw_upper[t_idx] - sync_start) / horizon)
        
        # B. Resource Scarcity (0 to 1): 1 means this task has barely enough HP available in the fleet
        scarcity = 1.0 - min(1.0, total_available_hp / (task_hp_req[t_idx] * 5.0 + 1e-6))
        
        # C. Spatio-temporal Efficiency (-1 to 0): Closer to 0 is better
        avg_travel = sum(t['travel_time'] for t in selected_tugs) / len(selected_tugs)
        efficiency = -(avg_travel / (horizon * 0.5))
        
        # D. Base Load Penalty
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_idx = abs(st['b_id']) - 1
                load_ratio = base_usage[st['b_id']] / base_caps[b_idx]
                base_penalty += 0.5 * (load_ratio ** 2)

        # Weighted Sum (Weights tuned for stability across scales)
        # Priority: Scarcity > Urgency > Efficiency
        total_score = (4.0 * scarcity) + (3.0 * urgency) + (1.5 * efficiency) - base_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
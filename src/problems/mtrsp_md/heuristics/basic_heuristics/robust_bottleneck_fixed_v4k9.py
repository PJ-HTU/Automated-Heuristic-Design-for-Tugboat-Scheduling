from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_fixed_v4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Adaptive Heuristic (Fixed).
    
    Fixes feasibility issues by ensuring:
    1. Fuel capacity is checked for the entire trip (Base -> Tasks -> Base).
    2. Base capacity is strictly enforced.
    3. Time propagation accounts for task duration and travel correctly.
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

    # 3. Calculate Tugboat States and Base Usage
    tug_states = []
    # Base IDs are -1, -2, ... -p. Map them to 0-indexed for base_caps access.
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Timing (use actual scheduled start time for precision)
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (earliest deadline)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Evaluate a reasonable subset of tasks to find the best feasibility-quality balance
    search_limit = min(len(uncompleted), 30)
    for tid in uncompleted[:search_limit]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: if not in use, check if base can send another
            if not tug['in_use']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # 1. Travel Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            early_start = max(arr_time, task_tw_lower[t_idx])
            
            # Check Time Window (C10)
            if early_start > task_tw_upper[t_idx] + 1e-6: continue
            
            # 2. Return Path Feasibility (C4 & C11)
            # Destination node mapping: n - b
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if early_start + task_durations[t_idx] + ret_time > horizon + 1e-6: continue
            
            # 3. Fuel Feasibility (C14)
            # Must be able to: travel to task + serve task + return to base
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            fuel_to_base = ret_time * tug_betas[k] * tug['hp']
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_to_base > tug_fuel_cap[k] + 1e-6:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Check if collective HP requirement can be met (C2)
        total_hp_available = sum(t['hp'] for t in feasible_tugs)
        if total_hp_available < task_hp_req[t_idx] - 1e-6: continue

        # Selection Strategy: Prioritize earliest arrival to conserve time
        feasible_tugs.sort(key=lambda x: (max(x['arr'], task_tw_lower[t_idx]), -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] - 1e-6: break
            
        if current_hp < task_hp_req[t_idx] - 1e-6: continue
        
        # Valid Coalition Found
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # --- Scoring ---
        # Urgency: Tasks close to their deadline
        urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 1.0)
        # Efficiency: Minimize total travel time
        travel_cost = sum(t['travel_time'] for t in selected_tugs)
        efficiency = 1.0 / (travel_cost + 1.0)
        # HP Matching: Avoid using massive tugboats for tiny tasks
        hp_matching = 1.0 / (current_hp / task_hp_req[t_idx])
        
        total_score = (urgency * 100) + (efficiency * 50) + (hp_matching * 20)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
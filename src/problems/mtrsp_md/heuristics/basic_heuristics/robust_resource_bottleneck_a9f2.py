from src.problems.mtrsp_md.components import *
import math

def robust_resource_bottleneck_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Bottleneck Heuristic (RRB).
    Fixes feasibility issues related to base capacity, synchronized start times,
    and precise fuel/time propagation for multi-base tugboat routing.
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
    
    EPS = 1e-6

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Calculate Current Tugboat States (Node, Time, Fuel, Base Load)
    tug_states = []
    # base_usage: maps base index (e.g., -1) to count of tugboats already dispatched
    base_usage = {}
    for b_idx in range(1, len(base_caps) + 1):
        base_usage[-b_idx] = 0
        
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
            'b_id': home_base, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k]
        })

    best_op = None
    max_score = -float('inf')
    
    # 4. Prioritize Urgent and Heavy Tasks
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:20] 
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity Check: Only if tug is starting its first task
            if not routes[k] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Reachability Check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Must arrive before or during the window
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # Potential start time for this specific tugboat
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # Return Path Feasibility (Mandatory for origin return)
            # Destination node mapping: n - b where b is negative
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            # Time window and Horizon check
            if earliest_start + task_durations[t_idx] + ret_time > horizon + EPS: continue
            
            # Fuel check (Total mission fuel: current + travel + service + return)
            f_req = (time_matrix[travel_key] * tug['beta'] * tug['hp']) + \
                    (task_durations[t_idx] * tug['alpha'] * tug['hp']) + \
                    (ret_time * tug['beta'] * tug['hp'])
            
            if tug['fuel'] + f_req > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'b_id': tug['b_id']
            })

        if not feasible_tugs: continue

        # Sort tugs by arrival time and horsepower efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        temp_base_usage = base_usage.copy()
        
        for ft in feasible_tugs:
            k_id = ft['id']
            # Re-check base capacity for the coalition (in case multiple tugs from same base are picked)
            if not routes[k_id]:
                if temp_base_usage[ft['b_id']] >= base_caps[abs(ft['b_id'])-1]:
                    continue
                temp_base_usage[ft['b_id']] += 1
                
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            
            if current_hp >= task_hp_req[t_idx] - EPS:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            
        # Final feasibility check for the coalition
        if current_hp < task_hp_req[t_idx] - EPS: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx] + EPS: continue

        # Scoring
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        efficiency = 1.0 - (sum(t['travel_time'] for t in selected_tugs) / (len(selected_tugs) * horizon))
        scarcity = 1.0 / (len(feasible_tugs) + 1e-3)
        
        total_score = (urgency * 10.0) + (efficiency * 5.0) + (scarcity * 8.0)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
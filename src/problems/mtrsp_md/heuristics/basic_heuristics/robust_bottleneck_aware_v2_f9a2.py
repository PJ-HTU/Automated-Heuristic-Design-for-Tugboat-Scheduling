from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_v2_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Aware Heuristic (RBAH).
    Fixes feasibility issues by implementing strict look-ahead checks for fuel, 
    time windows, and base capacity.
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

    # 3. Precise Tugboat State Tracking
    # We must calculate exactly how much fuel and time is used including return-to-base
    tug_states = []
    # Map base ID (e.g. -1) to index (0)
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    best_op = None
    max_score = -float('inf')
    
    # Sort tasks: Prioritize tightest deadlines and highest HP requirements
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    # Limit search for efficiency
    for tid in uncompleted[:30]:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            
            # FEASIBILITY CHECK: Base Capacity
            if not tug['in_use']:
                if base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                    continue
            
            # FEASIBILITY CHECK: Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            # FEASIBILITY CHECK: Time Window
            arr_time = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx] + 1e-6: continue
            
            # FEASIBILITY CHECK: Return to Base (Origin Return Constraint)
            # Base b has destination node n + |b|
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = earliest_start + task_durations[t_idx]
            total_time_with_return = finish_time + time_matrix[ret_key]
            if total_time_with_return > horizon + 1e-6: continue
            
            # FEASIBILITY CHECK: Fuel Capacity
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k] + 1e-6:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_needed': fuel_to_task + fuel_service,
                'is_new': not tug['in_use']
            })

        if not feasible_tugs: continue

        # Sort tugs by efficiency: least travel time and appropriate horsepower
        feasible_tugs.sort(key=lambda x: (x['travel_time'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] - 1e-6: break
            
        # Final HP feasibility check
        if current_hp < task_hp_req[t_idx] - 1e-6: continue
        
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Scoring logic (Strategic)
        urgency = 1.0 - (task_tw_upper[t_idx] - sync_start) / horizon
        hp_efficiency = task_hp_req[t_idx] / (current_hp + 1e-6)
        
        # Resource scarcity: how many tugs can reach this task?
        scarcity = 1.0 / (len(feasible_tugs) + 0.1)
        
        # Penalize using "new" tugboats if base is near capacity
        base_penalty = 0.0
        for st in selected_tugs:
            if st['is_new']:
                b_id = tug_bases[st['id']]
                base_penalty += (base_usage[b_id] / base_caps[abs(b_id)-1])

        score = (10.0 * urgency) + (5.0 * hp_efficiency) + (8.0 * scarcity) - (2.0 * base_penalty)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
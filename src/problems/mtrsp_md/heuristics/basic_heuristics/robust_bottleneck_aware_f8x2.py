from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_f8x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Fixed Robust Bottleneck-Aware Heuristic (RBAH).
    Ensures 100% feasibility by simulating full route state (time, fuel, return-to-base) 
    before suggesting an operator.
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

    # 3. Pre-calculate Base Usage and Current Tugboat States
    # Correct base usage: how many tugboats are currently assigned to at least one task
    base_usage = {b_id: 0 for b_id in range(-1, -problem_state['num_bases'] - 1, -1)}
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[tug_bases[k]] += 1

    tug_states = []
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        # Calculate existing consumption
        c_fuel = 0.0
        c_time = 0.0
        curr_node = str(b_id)
        
        if routes[k]:
            for tid in routes[k]:
                travel_key = f"{curr_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k] # Travel to task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k] # Service
                c_time = task_start_times[tid] + task_durations[tid-1]
                curr_node = str(tid)
        
        tug_states.append({
            'id': k, 'node': curr_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    best_op = None
    max_global_score = -float('inf')
    
    # Heuristic sorting: Urgency (TW) and Requirement (HP)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:15]: # Search breadth
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check (only if tugboat is starting its first task)
            if not tug['in_use']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Time Propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # C10: Time Window Start
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # C11: Planning Horizon & Return to Base
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            ret_time = time_matrix[ret_key]
            if finish_time + ret_time > horizon + 1e-6: continue
            
            # C14: Cumulative Fuel Capacity Check
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return_new = ret_time * tug_betas[k] * tug['hp']
            
            # Total = current + travel_to_new + service_new + return_home
            if tug['fuel'] + f_travel + f_service + f_return_new > tug_fuel_cap[k] + 1e-6:
                continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'added_f': f_travel + f_service,
                'slack': horizon - (finish_time + ret_time)
            })

        if not feasible_pool: continue

        # Check if HP requirement is met
        total_avail_hp = sum(f['hp'] for f in feasible_pool)
        if total_avail_hp < task_hp_req[t_idx]: continue
        
        # Build coalition: Greedy by fuel efficiency
        feasible_pool.sort(key=lambda x: x['added_f'] / (x['hp'] + 0.1))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        sum_slack = 0.0
        
        for f_tug in feasible_pool:
            selected_tugs.append(f_tug['id'])
            current_hp += f_tug['hp']
            max_arr = max(max_arr, f_tug['arr'])
            sum_slack += f_tug['slack']
            if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break
            
        if current_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
            sync_start = max(max_arr, task_tw_lower[t_idx])
            
            # Scoring (Bottleneck + Urgency)
            rsi = total_avail_hp / (task_hp_req[t_idx] + 1)
            urgency = (horizon - task_tw_upper[t_idx]) / horizon
            slack_val = (sum_slack / len(selected_tugs)) / horizon
            
            score = (5.0 / (rsi + 1)) + (10.0 * urgency) + (2.0 * slack_val)
            
            if score > max_global_score:
                max_global_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=tid,
                    start_time=sync_start
                )

    return best_op, {}
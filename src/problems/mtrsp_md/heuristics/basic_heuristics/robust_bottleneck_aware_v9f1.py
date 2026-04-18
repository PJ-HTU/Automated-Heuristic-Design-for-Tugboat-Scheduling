from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_v9f1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Resource-Aware Heuristic (RBRA).
    
    Fixes feasibility issues by implementing rigorous fuel recalculation, 
    strict base capacity tracking, and validated return-to-base paths.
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
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(1, len(base_caps) + 1)}
    
    for k in range(num_tugboats):
        home_base_idx = abs(tug_bases[k]) # 1, 2, ...
        # Calculate current consumed fuel (excluding the return arc, which we re-calculate)
        consumed_fuel = 0.0
        current_time = 0.0
        current_node = str(tug_bases[k]) # e.g., "-1"
        
        if routes[k]:
            base_usage[home_base_idx] += 1
            prev_node = str(tug_bases[k])
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                consumed_fuel += (travel_t * tug_betas[k] * tug_hp[k])
                # Task service
                consumed_fuel += (task_durations[tid-1] * tug_alphas[k] * tug_hp[k])
                current_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = str(tid)
            current_node = prev_node
            
        tug_states.append({
            'id': k, 
            'node': current_node, 
            'time': current_time, 
            'fuel_so_far': consumed_fuel,
            'home_base_idx': home_base_idx,
            'home_base_node': tug_bases[k]
        })

    # 4. Evaluation logic
    best_op = None
    max_score = -float('inf')
    
    # Prioritize tasks by urgency and requirement
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            is_first_task = not routes[k]
            
            # (C7) Base Capacity Check
            if is_first_task and base_usage[tug['home_base_idx']] >= base_caps[tug['home_base_idx']-1]:
                continue
            
            # (C12/C13) Time Propagation and Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # (C10) Time Window Check
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # (C4/C11) Return Path and Horizon Check
            dest_node = num_tasks + tug['home_base_idx']
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            if finish_time + time_matrix[ret_key] > horizon + 1e-6: continue
            
            # (C14) Comprehensive Fuel Check
            # Fuel = [Fuel already spent] + [Travel to this task] + [Service] + [Return to base]
            new_travel_fuel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            service_fuel = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            return_fuel = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = tug['fuel_so_far'] + new_travel_fuel + service_fuel + return_fuel
            if total_projected_fuel > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'earliest_start': start_time,
                'travel_dist': time_matrix[travel_key],
                'is_first': is_first_task
            })

        # (C1/C2) Resource Sufficiency Check
        if not feasible_tugs: continue
        total_hp = sum(t['hp'] for t in feasible_tugs)
        if total_hp < task_hp_req[t_idx] - 1e-6: continue
        
        # Collaborative Selection: Sort by earliest start time, then by HP efficiency
        feasible_tugs.sort(key=lambda x: (x['earliest_start'], -x['hp']))
        
        selected = []
        acc_hp = 0.0
        max_start = 0.0
        for ft in feasible_tugs:
            selected.append(ft)
            acc_hp += ft['hp']
            max_start = max(max_start, ft['earliest_start'])
            if acc_hp >= task_hp_req[t_idx] - 1e-6:
                break
            if len(selected) >= task_max_vessels[t_idx]:
                break
        
        if acc_hp < task_hp_req[t_idx] - 1e-6 or len(selected) > task_max_vessels[t_idx]:
            continue

        # Simple but robust scoring (Priority: Urgency > Efficiency)
        urgency_score = (horizon - max_start) / horizon
        efficiency_score = 1.0 / (1.0 + sum(t['travel_dist'] for t in selected))
        
        total_score = (urgency_score * 100.0) + (efficiency_score * 10.0)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected],
                task_id=tid,
                start_time=max_start
            )

    return best_op, {}
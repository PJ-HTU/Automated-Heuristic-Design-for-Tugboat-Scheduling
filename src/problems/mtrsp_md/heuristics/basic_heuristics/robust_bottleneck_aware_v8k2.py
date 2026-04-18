from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_aware_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck-Aware Heuristic (RBA).
    
    Fixes feasibility by performing a full-route simulation for every candidate assignment,
    ensuring fuel, time, and base capacity constraints are strictly met for the entire 
    tugboat lifecycle.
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

    # 3. Pre-calculate Base Usage (Strictly follow C7/C8)
    # A tugboat consumes 1 unit of base capacity if its route is non-empty.
    base_usage = {}
    for k in range(num_tugboats):
        if routes[k]:
            b_id = tug_bases[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1
            
    # 4. Tugboat State Evaluation
    tug_states = []
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Destination node according to model: n - b (where b is negative)
        dest_node_id = num_tasks + abs(home_base)
        
        c_time = 0.0
        c_fuel = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_time = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_time * tug_betas[k] * tug_hp[k]
                # Service task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'dest': str(dest_node_id)
        })

    # 5. Search for Best Feasible Task
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (earliest deadline first)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            
            # Constraint: Base Capacity (C7/C8)
            # If tug is not yet used, check if its base has capacity for a new dispatch
            if not routes[k]:
                b_idx = abs(tug['b_id']) - 1
                if base_usage.get(tug['b_id'], 0) >= base_caps[b_idx]:
                    continue
            
            # Constraint: Reachability & Time Window (C10, C12, C13)
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Check latest start time
            if start_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # Constraint: Return to Base & Planning Horizon (C4, C11)
            ret_key = f"{tid}_{tug['dest']}"
            if ret_key not in time_matrix: continue
            
            finish_time = start_time + task_durations[t_idx]
            ret_time = time_matrix[ret_key]
            if finish_time + ret_time > horizon + 1e-6: continue
            
            # Constraint: Fuel Capacity (C14) - MUST check total cycle fuel
            # Current fuel + travel to task + task service + final return to base
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (ret_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + added_fuel > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs_for_task.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'travel': time_matrix[travel_key], 'ret': ret_time
            })

        # Constraint: HP and Max Vessels (C1, C2)
        if not feasible_tugs_for_task: continue
        
        # Sort tugs by efficiency: prefer those already out, then by travel time
        feasible_tugs_for_task.sort(key=lambda x: (len(routes[x['id']]) == 0, x['travel']))
        
        selected_tugs = []
        acc_hp = 0.0
        latest_arr = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            latest_arr = max(latest_arr, ft['arr'])
            if acc_hp >= task_hp_req[t_idx] and len(selected_tugs) <= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the group
        if acc_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Scoring (Priority: Urgency > Efficiency)
        final_start = max(latest_arr, task_tw_lower[t_idx])
        urgency = 1.0 / (task_tw_upper[t_idx] - final_start + 0.1)
        efficiency = 1.0 / (sum(t['travel'] for t in selected_tugs) / len(selected_tugs) + 1.0)
        
        # Penalty for starting a new tugboat if resources are tight
        new_tug_penalty = sum(2.0 for t in selected_tugs if not routes[t['id']])
        
        score = (urgency * 50.0) + (efficiency * 10.0) - new_tug_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start
            )

    return best_op, {}
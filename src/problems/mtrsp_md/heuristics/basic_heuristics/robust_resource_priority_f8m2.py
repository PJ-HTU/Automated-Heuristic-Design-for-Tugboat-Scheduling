from src.problems.mtrsp_md.components import *
import math

def robust_resource_priority_f8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Aware Priority (RRAP) Heuristic.
    Fixed version with rigorous feasibility checks for multi-base constraints.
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

    # 3. Pre-calculate Tugboat States (Rigorous Fuel/Time Tracking)
    tug_states = []
    # Base usage tracking (using indices 0..p-1 for base_caps)
    base_usage = {b_idx: 0 for b_idx in range(len(base_caps))}
    
    for k in range(num_tugboats):
        home_base_id = tug_bases[k] # e.g., -1, -2
        b_idx = abs(home_base_id) - 1
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base_id)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev = str(home_base_id)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev}_{tid}"
                c_fuel += time_matrix.get(travel_key, 0.0) * tug_betas[k] * tug_hp[k]
                # Serve task
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                # Time is determined by task_start_times
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 
            'fuel_spent': c_fuel, 'b_id': home_base_id, 'b_idx': b_idx
        })

    # 4. Evaluate Potential Assignments
    best_op = None
    max_score = -float('inf')

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for k in range(num_tugboats):
            tug = tug_states[k]
            
            # Constraint: Base Capacity (only if tugboat is starting its first task)
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']]:
                continue
            
            # Constraint: Reachability
            t_key = f"{tug['node']}_{tid}"
            if t_key not in time_matrix:
                continue
                
            # Time Window Check
            arr_time = tug['time'] + time_matrix[t_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx]:
                continue

            # Constraint: Return to Base (Look-ahead)
            # Must be able to return to home base AFTER completing this task
            dest_node = num_tasks + abs(tug['b_id'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix:
                continue
            
            return_travel_time = time_matrix[return_key]
            finish_time = start_time + task_durations[t_idx]
            
            if finish_time + return_travel_time > horizon:
                continue
                
            # Constraint: Fuel Capacity (Cumulative)
            fuel_to_task = time_matrix[t_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_back = return_travel_time * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = tug['fuel_spent'] + fuel_to_task + fuel_service + fuel_back
            if total_projected_fuel > tug_fuel_cap[k]:
                continue

            feasible_tugs_for_task.append({
                'id': k,
                'ready_time': start_time,
                'travel_dist': time_matrix[t_key],
                'hp': tug_hp[k]
            })

        if not feasible_tugs_for_task:
            continue

        # Sort tugboats to prioritize efficiency (least travel, then earliest ready)
        feasible_tugs_for_task.sort(key=lambda x: (x['ready_time'], x['travel_dist']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        final_start_time = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            accumulated_hp += ft['hp']
            final_start_time = max(final_start_time, ft['ready_time'])
            
            if accumulated_hp >= task_hp_req[t_idx]:
                break
        
        # Collaborative Feasibility Final Check
        if accumulated_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Double check: if multiple tugs are used, the one arriving latest determines start.
        # Can ALL selected tugs still return to base if they start at final_start_time?
        valid_group = True
        for st in selected_tugs:
            k_id = st['id']
            dest_node = num_tasks + abs(tug_bases[k_id])
            ret_key = f"{tid}_{dest_node}"
            if final_start_time + task_durations[t_idx] + time_matrix[ret_key] > horizon:
                valid_group = False
                break
        
        if not valid_group:
            continue

        # 5. Strategic Scoring
        # Urgency: Tasks closer to their deadline
        urgency = 1.0 - (task_tw_upper[t_idx] - final_start_time) / horizon
        # Efficiency: Minimize travel relative to duration
        total_travel = sum(t['travel_dist'] for t in selected_tugs)
        efficiency = 1.0 / (1.0 + total_travel)
        
        score = (urgency * 10.0) + (efficiency * 5.0) - (len(selected_tugs) * 2.0)

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=final_start_time
            )

    return best_op, {}
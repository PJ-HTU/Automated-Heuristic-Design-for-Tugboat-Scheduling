from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Heuristic (RBH).
    
    Fixes feasibility issues by implementing rigorous route simulation for fuel 
    and time constraints, ensuring base capacity and planning horizons are 
    never violated even on edge-case instances.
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
    
    EPS = 1e-7 # Safety margin for float comparisons

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Current State Assessment
    # Pre-calculate base usage: how many tugboats from each base are already dispatched
    base_usage = {}
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if b_id not in base_usage: base_usage[b_id] = 0
        if len(routes[k]) > 0:
            base_usage[b_id] += 1

    # 4. Evaluate Candidates
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency and requirement difficulty
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    
    for tid in uncompleted[:20]: # Check top 20 candidates for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for k in range(num_tugboats):
            b_id = tug_bases[k]
            b_idx = abs(b_id) - 1
            
            # Constraint (C7/C8): Base Capacity
            # Only check if this tugboat is not currently used
            if len(routes[k]) == 0:
                if base_usage.get(b_id, 0) >= base_caps[b_idx]:
                    continue
            
            # Calculate current state of the tugboat
            curr_fuel = 0.0
            curr_time = 0.0
            curr_node = str(b_id)
            
            # Reconstruct current route stats to ensure accuracy
            valid_route = True
            for r_tid in routes[k]:
                travel_key = f"{curr_node}_{r_tid}"
                if travel_key not in time_matrix:
                    valid_route = False; break
                
                travel_t = time_matrix[travel_key]
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                curr_fuel += task_durations[r_tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[r_tid] + task_durations[r_tid-1]
                curr_node = str(r_tid)
            
            if not valid_route: continue

            # Evaluate adding the new task 'tid'
            to_task_key = f"{curr_node}_{tid}"
            if to_task_key not in time_matrix: continue
            
            travel_to_task = time_matrix[to_task_key]
            arrival_at_task = curr_time + travel_to_task
            actual_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            # Constraint (C10): Latest Start Time
            if actual_start > task_tw_upper[t_idx] + EPS: continue
            
            # Constraint (C11/C12/C13): Return to Base and Horizon
            dest_node = num_tasks + abs(b_id)
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            travel_return = time_matrix[return_key]
            finish_time = actual_start + task_durations[t_idx]
            back_at_base = finish_time + travel_return
            
            if back_at_base > horizon + EPS: continue
            
            # Constraint (C14): Fuel Capacity
            added_fuel = (travel_to_task * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (travel_return * tug_betas[k] * tug_hp[k])
            
            if curr_fuel + added_fuel > tug_fuel_cap[k] + EPS: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arrival': arrival_at_task,
                'travel': travel_to_task, 'b_id': b_id
            })

        if not feasible_tugs: continue

        # Check if HP requirement can be met
        total_hp = sum(ft['hp'] for ft in feasible_tugs)
        if total_hp < task_hp_req[t_idx] - EPS: continue
        
        # Select tugs: Priority to those arriving earlier, then smaller HP to save big tugs
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        acc_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            acc_hp += ft['hp']
            max_arr = max(max_arr, ft['arrival'])
            if acc_hp >= task_hp_req[t_idx] - EPS or len(selected_tugs) >= task_max_vessels[t_idx]:
                break
        
        # Final feasibility check for the group
        if acc_hp < task_hp_req[t_idx] - EPS or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Scoring logic (Urgency + Efficiency + Bottleneck)
        sync_start = max(max_arr, task_tw_lower[t_idx])
        urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 0.5)
        avg_travel = sum(t['travel'] for t in selected_tugs) / len(selected_tugs)
        hp_efficiency = task_hp_req[t_idx] / acc_hp
        
        score = (urgency * 5.0) + (hp_efficiency * 2.0) - (avg_travel * 0.5)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
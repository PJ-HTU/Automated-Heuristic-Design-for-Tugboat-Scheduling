from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_fixed_v9s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Fixed Robust Bottleneck Heuristic.
    Ensures feasibility by accurately tracking fuel, base capacity, and time 
    propagation across multi-tugboat assignments.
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

    # 3. Precise Tugboat State Calculation
    tug_states = []
    # base_usage: maps base_id (e.g., -1) to count of tugboats currently dispatched
    base_usage = {-(i+1): 0 for i in range(len(base_caps))}
    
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
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'home_base': home_base, 'hp': tug_hp[k], 'base_idx': abs(home_base)-1
        })

    # 4. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort candidates by urgency (deadline) to prioritize critical tasks
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))
    candidates = uncompleted[:min(len(uncompleted), 30)]
    
    for tid in candidates:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check - if tugboat is currently at base, check if base can dispatch more
            if not routes[k] and base_usage[tug['home_base']] >= base_caps[tug['base_idx']]:
                continue
            
            # C12/C13: Reachability check
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest start restricted by time window
            if arr_time > task_tw_upper[t_idx] + 1e-6: continue
            
            # C4/C9: Return path check (Must return to home base)
            dest_node = num_tasks + abs(tug['home_base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # C11/C14: Fuel & Horizon check including the return leg
            # Important: we must calculate fuel including the return leg to ensure feasibility
            ret_time = time_matrix[ret_key]
            
            # Fuel for this specific movement
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            fuel_to_base = ret_time * tug_betas[k] * tug['hp']
            
            total_projected_fuel = tug['fuel'] + fuel_to_task + fuel_service + fuel_to_base
            if total_projected_fuel > tug_fuel_cap[k] + 1e-6: continue
            
            feasible_tugs_for_task.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'ret_time': ret_time,
                'home_base': tug['home_base']
            })

        if not feasible_tugs_for_task: continue

        # Check if collective horsepower requirement (C2) can be met
        total_hp_avail = sum(t['hp'] for t in feasible_tugs_for_task)
        if total_hp_avail < task_hp_req[t_idx] - 1e-6: continue
        
        # Selection Strategy: Prioritize tugs already out of base, then by arrival time
        feasible_tugs_for_task.sort(key=lambda x: (0 if routes[x['id']] else 1, x['arr']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr_for_coalition = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr_for_coalition = max(max_arr_for_coalition, ft['arr'])
            if current_hp >= task_hp_req[t_idx] - 1e-6: break
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            
        # Final validation of selection
        if current_hp < task_hp_req[t_idx] - 1e-6 or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Synchronization start time (C10)
        sync_start = max(max_arr_for_coalition, task_tw_lower[t_idx])
        
        # Double check horizon after synchronization
        if sync_start + task_durations[t_idx] > horizon + 1e-6:
            continue

        # Scoring Logic (Bottleneck-Weighted)
        rsi = total_hp_avail / (task_hp_req[t_idx] + 1.0)
        s_bottleneck = 1.0 / (1.0 + rsi)
        s_urgency = (sync_start - task_tw_lower[t_idx]) / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 0.1)
        
        # Base scarcity: favor tugs from bases with more remaining capacity
        base_scores = []
        for st in selected_tugs:
            rem = base_caps[abs(st['home_base'])-1] - base_usage[st['home_base']]
            base_scores.append(rem / base_caps[abs(st['home_base'])-1])
        s_base = sum(base_scores) / len(base_scores)

        total_score = (5.0 * s_bottleneck) + (2.0 * s_urgency) + (1.0 * s_base)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
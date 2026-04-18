from src.problems.mtrsp_md.components import *
import math

def robust_resource_matching_v9s3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Matching with Strict Feasibility (RRM-SF).
    
    Fixes feasibility by:
    1. Tracking full-route fuel consumption (Base -> Tasks -> Base).
    2. Enforcing strict base capacity limits.
    3. Ensuring synchronized start times for collaborative tasks.
    4. Validating the return-to-base leg within the planning horizon.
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

    # 3. Calculate Accurate Tugboat States
    # We must know the current fuel, time, and position, AND ensure return-to-base is possible.
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        base_usage[home_base] += (1 if routes[k] else 0)
        
        curr_node = str(home_base)
        curr_time = 0.0
        curr_fuel = 0.0
        
        if routes[k]:
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_time = time_matrix.get(f"{prev_node}_{tid}", 0.0)
                # Task execution
                start_t = task_start_times[tid]
                duration = task_durations[tid-1]
                
                curr_fuel += travel_time * tug_betas[k] * tug_hp[k]
                curr_fuel += duration * tug_alphas[k] * tug_hp[k]
                curr_time = start_t + duration
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'home_base': home_base, 'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    candidates = []
    # Sort tasks by urgency (earliest deadline)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_pool = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity check (only if starting a new route)
            if not tug['active']:
                b_idx = abs(tug['home_base']) - 1
                if base_usage[tug['home_base']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start given this tugboat
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Check if arrival is too late
            if earliest_start > task_tw_upper[t_idx] + 1e-9: continue
            
            # C4/C9/C14: Fuel and Return-to-Base Check
            dest_node = num_tasks + abs(tug['home_base'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * tug['hp']
            f_return = time_matrix[ret_key] * tug_betas[k] * tug['hp']
            
            # Total fuel must include the return leg to be feasible
            if tug['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k] + 1e-9: continue
            
            # C11: Planning Horizon Check (must be able to finish task and return)
            if earliest_start + task_durations[t_idx] + time_matrix[ret_key] > horizon + 1e-9: continue
            
            feasible_pool.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'cost': f_travel + f_service, 'active': tug['active']
            })

        # C2: Check if combined horsepower meets requirement
        total_hp = sum(p['hp'] for p in feasible_pool)
        if total_hp < task_hp_req[t_idx] - 1e-9:
            continue

        # Build Coalition (Greedy selection: prefer active tugs to save base capacity, then by cost)
        feasible_pool.sort(key=lambda x: (not x['active'], x['cost'] / (x['hp'] + 1e-7)))
        
        selected_tugs = []
        current_hp = 0.0
        for p in feasible_pool:
            selected_tugs.append(p)
            current_hp += p['hp']
            if current_hp >= task_hp_req[t_idx] - 1e-9:
                if len(selected_tugs) <= task_max_vessels[t_idx]:
                    # Synchronize start time across all tugs in coalition
                    sync_start = max(max(t['arr'] for t in selected_tugs), task_tw_lower[t_idx])
                    
                    # Final check: does the synchronized start violate the window?
                    if sync_start <= task_tw_upper[t_idx] + 1e-9:
                        candidates.append({
                            'tid': tid,
                            'tugs': [t['id'] for t in selected_tugs],
                            'start_time': sync_start,
                            'hp_ratio': current_hp / (task_hp_req[t_idx] + 1e-6),
                            'cost': sum(t['cost'] for t in selected_tugs),
                            'urgency': (horizon - task_tw_upper[t_idx]) / horizon
                        })
                    break # Found a valid coalition for this task
            if len(selected_tugs) >= task_max_vessels[t_idx]:
                break

    if not candidates:
        return None, {}

    # 5. Scoring
    # Prioritize tasks with fewer resource options and higher urgency
    best_op = None
    max_score = -float('inf')
    
    for c in candidates:
        # Score components (normalized roughly 0-1)
        # 1. Bottleneck (Low HP ratio means this task is harder to satisfy)
        s_bottleneck = 1.0 / (c['hp_ratio'] + 0.1)
        # 2. Urgency
        s_urgency = c['urgency']
        # 3. Efficiency (Lower cost is better)
        s_efficiency = 1.0 / (c['cost'] + 100.0)
        
        score = (10.0 * s_bottleneck) + (5.0 * s_urgency) + (2.0 * s_efficiency)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=c['tugs'],
                task_id=c['tid'],
                start_time=c['start_time']
            )

    return best_op, {}
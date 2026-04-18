from src.problems.mtrsp_md.components import *
import math

def robust_resource_coupling_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Spatio-Temporal Resource Coupling (R-STRC) Heuristic.
    
    Fixes feasibility by:
    1. Precise fuel tracking (including mandatory return-to-base legs).
    2. Correct base destination node mapping (n - b).
    3. Strict validation of time windows and planning horizons for all collaborative members.
    """
    
    # 1. Extract Problem Data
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

    # 3. Calculate Current Tugboat States (Exact)
    tug_states = []
    # Base indices are negative (-1, -2...). Map them to 0-indexed capacity list.
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        # Base return node: n - b
        dest_node = num_tasks + abs(home_base)
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Serve task
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            curr_node = prev
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'dest': dest_node, 'hp': tug_hp[k], 'is_dispatched': len(routes[k]) > 0
        })

    # 4. Evaluate Feasible Operators
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by earliest deadline (EDF) and then horsepower
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], -task_hp_req[x-1]))

    for tid in uncompleted:
        t_idx = tid - 1
        candidates = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Capacity Check
            if not tug['is_dispatched'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # Distance/Time from current node to task entrance
            key_to_task = f"{tug['node']}_{tid}"
            # Distance/Time from task exit to home base return node
            key_to_base = f"{tid}_{tug['dest']}"
            
            if key_to_task not in time_matrix or key_to_base not in time_matrix:
                continue
                
            t_travel = time_matrix[key_to_task]
            t_return = time_matrix[key_to_base]
            
            # Timing calculation
            arrival_at_task = tug['time'] + t_travel
            earliest_start = max(arrival_at_task, task_tw_lower[t_idx])
            
            # C10 & C11: Time Window and Horizon Check
            if earliest_start > task_tw_upper[t_idx]:
                continue
            if earliest_start + task_durations[t_idx] + t_return > horizon:
                continue
                
            # C14: Fuel Check (Must include the return trip to base)
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_transit = (t_travel + t_return) * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_service + fuel_transit > tug_fuel_cap[k]:
                continue
            
            candidates.append({
                'id': k, 'arrival': arrival_at_task, 'earliest_start': earliest_start,
                'hp': tug['hp'], 'fuel_inc': fuel_service + fuel_transit
            })

        if not candidates:
            continue

        # Sort candidates to find the best coalition (earliest arrival first)
        candidates.sort(key=lambda x: x['earliest_start'])
        
        selected_tugs = []
        total_hp = 0.0
        required_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        
        # Build coalition
        latest_arrival = 0.0
        for cand in candidates:
            selected_tugs.append(cand)
            total_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if total_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Check C1 & C2
        if total_hp < required_hp or len(selected_tugs) > max_vessels:
            continue
            
        # Final feasibility check for the group start time
        actual_start = max(latest_arrival, task_tw_lower[t_idx])
        if actual_start > task_tw_upper[t_idx]:
            continue # Group cannot start within window

        # 5. Scoring Strategy
        # Priority: Urgency, resource efficiency, and avoiding base depletion
        slack = task_tw_upper[t_idx] - actual_start
        urgency_score = 100.0 / (slack + 1.0)
        
        # Efficiency: total fuel added vs horsepower provided
        total_fuel_inc = sum(t['fuel_inc'] for t in selected_tugs)
        efficiency_score = total_hp / (total_fuel_inc + 1e-6)
        
        # Penalty for using "fresh" tugboats when base capacity is low
        base_penalty = 0.0
        for st in selected_tugs:
            if not tug_states[st['id']]['is_dispatched']:
                b_idx = abs(tug_bases[st['id']]) - 1
                if base_caps[b_idx] - base_usage[tug_bases[st['id']]] <= 1:
                    base_penalty += 50.0

        score = urgency_score + 10.0 * efficiency_score - base_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=actual_start
            )

    return best_op, {}
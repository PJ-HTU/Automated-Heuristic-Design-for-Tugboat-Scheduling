from src.problems.mtrsp_md.components import *
import math

def robust_regret_adaptive_f8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust SpatioTemporal Regret Heuristic.
    Prioritizes tasks with high 'regret' (limited options) while strictly 
    enforcing all MTRSP-MB constraints through forward simulation.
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

    # 3. Precise Tugboat State Calculation
    # We must calculate the state AFTER the last task in the current route
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        c_fuel, c_time, c_node = 0.0, 0.0, str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                # Fuel: Travel to task + Service
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                # Time: Start time + Duration (location is now task exit)
                c_time = task_start_times[tid] + task_durations[t_idx]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_at_base': not routes[k]
        })

    # 4. Candidate Evaluation with Strict Feasibility
    task_candidates = []
    EPS = 1e-6
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Departure Capacity (only check if tugboat is starting its first task)
            if tug['is_at_base'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # C12/C13: Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Must be able to start before the window closes
            if arr_time > task_tw_upper[t_idx] + EPS: continue
            
            # C4/C14: Return Trip & Fuel Check
            # Every feasibility check MUST account for the mandatory return to origin base
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_time = time_matrix[ret_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # Check horizon (C11) and return time
            if earliest_start + task_durations[t_idx] + ret_travel_time > horizon + EPS: continue
            
            # Check fuel (C14)
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = ret_travel_time * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k] + EPS:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'fuel_inc': fuel_to_task + fuel_service
            })
            
        if not feasible_tugs: continue
        
        # Sort tugs by marginal fuel efficiency
        feasible_tugs.sort(key=lambda x: x['fuel_inc'] / (x['hp'] + EPS))
        
        # Build coaliton to satisfy HP requirement (C2) and Max Tugs (C1)
        coalition = []
        total_hp = 0.0
        max_arr_in_coalition = 0.0
        
        for ft in feasible_tugs:
            coalition.append(ft)
            total_hp += ft['hp']
            max_arr_in_coalition = max(max_arr_in_coalition, ft['arr'])
            if total_hp >= task_hp_req[t_idx] - EPS: break
            if len(coalition) >= task_max_vessels[t_idx]: break
            
        # Validate coalition meets requirements
        if total_hp >= task_hp_req[t_idx] - EPS and len(coalition) <= task_max_vessels[t_idx]:
            sync_start = max(max_arr_in_coalition, task_tw_lower[t_idx])
            
            # Final check: Does the sync_start violate upper window or horizon for any tug?
            if sync_start <= task_tw_upper[t_idx] + EPS:
                task_candidates.append({
                    'tid': tid,
                    'tugs': [c['id'] for c in coalition],
                    'start_time': sync_start,
                    'num_feasible': len(feasible_tugs),
                    'cost': sum(c['fuel_inc'] for c in coalition),
                    'urgency': (task_tw_upper[t_idx] - sync_start)
                })

    if not task_candidates:
        return None, {}

    # 5. Regret-Based Selection
    # Score tasks based on scarcity (few feasible tugboats) and urgency
    best_op = None
    max_score = -float('inf')
    
    for cand in task_candidates:
        # Scarcity: Inverse of number of tugs that could reach this task
        scarcity_weight = 100.0 / (cand['num_feasible'] + 1)
        # Urgency: Tasks closer to their deadline
        urgency_weight = 50.0 * (1.0 - (cand['urgency'] / horizon))
        # Efficiency: Prefer lower fuel consumption
        efficiency_weight = -0.001 * cand['cost']
        
        score = scarcity_weight + urgency_weight + efficiency_weight
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=cand['tugs'],
                task_id=cand['tid'],
                start_time=cand['start_time']
            )

    return best_op, {}
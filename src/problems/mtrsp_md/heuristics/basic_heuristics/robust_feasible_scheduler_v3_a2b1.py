from src.problems.mtrsp_md.components import *
import math

def robust_feasible_scheduler_v3_a2b1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Feasible Scheduler (RFS).
    
    Fixes:
    - Precise Base Capacity tracking (only counts new departures).
    - Synchronized Coalition Start Times (all tugs must arrive by max_arr).
    - Strict Fuel Validation including the return journey for every tugboat.
    - Floating point safety (EPSILON).
    """
    EPSILON = 1e-6
    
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

    # 3. Calculate Precise Tugboat States
    # We must know exactly where each tugboat is, its current fuel, and time.
    tug_states = []
    # Base usage only counts tugboats that have at least one task in their route
    base_usage = {b_idx: 0 for b_idx in range(1, problem_state['num_bases'] + 1)}
    
    for k in range(num_tugboats):
        # b_val is -1, -2, etc. 
        b_val = tug_bases[k]
        b_idx = abs(b_val)
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(b_val)
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev_node = str(b_val)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_time * tug_betas[k] * tug_hp[k]
                
                # Service at task
                # Use actual assigned start time for precision
                s_time = task_start_times[tid]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = s_time + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_val': b_val, 'b_idx': b_idx, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluate Potential Tasks
    candidates = []
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for ts in tug_states:
            k = ts['id']
            # Constraint: Base Capacity (Only if starting a new route)
            if not ts['in_use'] and base_usage[ts['b_idx']] >= base_caps[ts['b_idx'] - 1]:
                continue
            
            # Constraint: Reachability and Time Window
            travel_key = f"{ts['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = ts['time'] + time_matrix[travel_key]
            # Must be able to start before the window closes
            if arr_time > task_tw_upper[t_idx] + EPSILON: continue
            
            # Constraint: Return to Base (Feasibility check for fuel and horizon)
            dest_node = num_tasks + ts['b_idx']
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # Earliest possible start for this specific tugboat
            earliest_start_k = max(arr_time, task_tw_lower[t_idx])
            ret_time = time_matrix[ret_key]
            
            # Must finish and return within horizon
            if earliest_start_k + task_durations[t_idx] + ret_time > horizon + EPSILON: continue
            
            # Fuel check: current + travel + service + return
            f_travel = time_matrix[travel_key] * tug_betas[k] * ts['hp']
            f_service = task_durations[t_idx] * tug_alphas[k] * ts['hp']
            f_return = ret_time * tug_betas[k] * ts['hp']
            
            if ts['fuel'] + f_travel + f_service + f_return > tug_fuel_cap[k] + EPSILON: continue
            
            feasible_tugs_for_task.append({
                'id': k, 'hp': ts['hp'], 'arr': arr_time, 
                'fuel_cost': f_travel + f_service
            })

        if not feasible_tugs_for_task: continue
        
        # 5. Greedy Coalition Building
        # Sort by arrival time (to minimize delay) and then fuel efficiency
        feasible_tugs_for_task.sort(key=lambda x: (max(x['arr'], task_tw_lower[t_idx]), x['fuel_cost']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr_in_coalition = 0.0
        total_fuel_for_coalition = 0.0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft['id'])
            current_hp += ft['hp']
            max_arr_in_coalition = max(max_arr_in_coalition, ft['arr'])
            total_fuel_for_coalition += ft['fuel_cost']
            
            if current_hp >= task_hp_req[t_idx] - EPSILON:
                break
        
        # 6. Final Feasibility Verification for the Coalition
        if (current_hp >= task_hp_req[t_idx] - EPSILON) and (len(selected_tugs) <= task_max_vessels[t_idx]):
            actual_start = max(max_arr_in_coalition, task_tw_lower[t_idx])
            
            # Ensure the synchronized start time doesn't violate any tug's individual constraints
            is_coalition_feasible = True
            if actual_start > task_tw_upper[t_idx] + EPSILON:
                is_coalition_feasible = False
            else:
                for k_id in selected_tugs:
                    ts = tug_states[k_id]
                    dest_node = num_tasks + ts['b_idx']
                    ret_time = time_matrix[f"{tid}_{dest_node}"]
                    if actual_start + task_durations[t_idx] + ret_time > horizon + EPSILON:
                        is_coalition_feasible = False
                        break
            
            if is_coalition_feasible:
                # Scoring: Prioritize tasks with tighter windows and lower resource usage
                urgency = (task_tw_upper[t_idx] - actual_start)
                # Heuristic score: High for urgent tasks and efficient tugboat usage
                score = 1000.0 - urgency * 10.0 - (total_fuel_for_coalition * 0.01)
                
                candidates.append({
                    'op': AppendTaskOperator(tugboat_ids=selected_tugs, task_id=tid, start_time=actual_start),
                    'score': score
                })

    if not candidates:
        return None, {}

    # Select the best candidate based on the score
    best_candidate = max(candidates, key=lambda x: x['score'])
    return best_candidate['op'], {}
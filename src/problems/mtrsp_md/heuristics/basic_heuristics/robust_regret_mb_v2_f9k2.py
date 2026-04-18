from src.problems.mtrsp_md.components import Solution, AppendTaskOperator
import math

def robust_regret_mb_v2_f9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Improved Multi-Factor Regret Heuristic with strict feasibility enforcement.
    Ensures fuel, base capacity, and collaborative timing constraints are met.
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

    # 3. Pre-calculate Tugboat States & Base Usage
    # Base IDs are -1, -2, ... -p. Map them to 0-indexed for base_caps access.
    base_usage = {} # base_id (negative) -> count
    tug_states = []
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        base_usage[home_base] = base_usage.get(home_base, 0)
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev = str(home_base)
            for tid in routes[k]:
                # Fuel: travel to task + service
                travel_key = f"{prev}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'home_base': home_base
        })

    # 4. Evaluate Tasks
    task_candidates = []
    # Heuristic: limit search to most urgent tasks to keep efficiency
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted[:20]:
        t_idx = tid - 1
        feasible_tugs_for_task = []
        
        for tug in tug_states:
            k = tug['id']
            b_id = tug['home_base']
            
            # (C7/C8) Base Capacity Check: Only if tugboat is starting its first task
            if not routes[k] and base_usage[b_id] >= base_caps[abs(b_id)-1]:
                continue
            
            # (C12/C13) Time Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest start time is limited by arrival and time window
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # (C11/C4) Return to Base Check
            # Node formula: n - b (where b is negative base index)
            dest_node = num_tasks + abs(b_id)
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_time = time_matrix[ret_key]
            if earliest_start + task_durations[t_idx] + ret_travel_time > horizon:
                continue
            
            # (C14) Fuel Capacity Check (Total including new return trip)
            new_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                       (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                       (ret_travel_time * tug_betas[k] * tug_hp[k])
            
            if tug['fuel'] + new_fuel > tug_fuel_cap[k]:
                continue
                
            feasible_tugs_for_task.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 'cost': new_fuel
            })

        if not feasible_tugs_for_task:
            continue
            
        # Try to build the best coalition (min start time, then min fuel)
        feasible_tugs_for_task.sort(key=lambda x: (x['arr'], x['cost']))
        
        def find_coalition(tugs):
            sel, cur_hp, max_arr = [], 0.0, 0.0
            for t in tugs:
                sel.append(t)
                cur_hp += t['hp']
                max_arr = max(max_arr, t['arr'])
                if cur_hp >= task_hp_req[t_idx] and len(sel) <= task_max_vessels[t_idx]:
                    return sel, max_arr, True
                if len(sel) >= task_max_vessels[t_idx]:
                    break
            return None, 0, False

        best_c, best_arr, found = find_coalition(feasible_tugs_for_task)
        if not found: continue
        
        # Calculate Regret (using 2nd best start time)
        regret = 0.0
        if len(feasible_tugs_for_task) > len(best_c):
            # Try building without the most critical tug
            alt_c, alt_arr, alt_found = find_coalition(feasible_tugs_for_task[1:])
            regret = (alt_arr - best_arr) if alt_found else 5.0
        
        # Scoring: Priority to high regret and tight time windows
        urgency = 1.0 - (task_tw_upper[t_idx] - max(best_arr, task_tw_lower[t_idx])) / horizon
        score = (regret * 3.0) + (urgency * 10.0)
        
        task_candidates.append({
            'op': AppendTaskOperator(
                tugboat_ids=[t['id'] for t in best_c], 
                task_id=tid, 
                start_time=max(best_arr, task_tw_lower[t_idx])
            ),
            'score': score
        })

    if not task_candidates:
        return None, {}

    # Select candidate with highest score
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}
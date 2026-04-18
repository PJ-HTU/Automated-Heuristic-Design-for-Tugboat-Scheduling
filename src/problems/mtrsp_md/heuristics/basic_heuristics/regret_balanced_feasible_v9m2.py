from src.problems.mtrsp_md.components import *
import math

def regret_balanced_feasible_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Regret-Balanced Feasible Heuristic (RBFH) - Version v9m2
    
    Fixes critical feasibility issues regarding:
    1. Cumulative fuel consumption tracking.
    2. Synchronized start times for collaborative tugboats.
    3. Correct base capacity utilization.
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

    # 2. Filter Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Pre-calculate Accurate Tugboat States
    # We must calculate current fuel consumption by simulating the existing route
    tug_states = []
    base_usage = {b_id: 0 for b_id in range(-1, -num_bases - 1, -1)}
    
    # Count how many tugboats are already dispatched from each base
    for k in range(num_tugboats):
        if routes[k]:
            base_usage[tug_bases[k]] += 1

    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                t_key = f"{prev_node}_{tid}"
                travel_time = time_matrix.get(t_key, 0.0)
                curr_fuel += travel_time * tug_betas[k] * tug_hp[k]
                
                # Service task
                s_time = task_start_times[tid]
                curr_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                curr_time = s_time + task_durations[tid-1]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_dispatched': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    task_candidates = []
    # Narrow search to improve efficiency but keep enough for regret calculation
    search_space = sorted(uncompleted, key=lambda x: task_tw_lower[x-1])[:30]
    
    for tid in search_space:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if tugboat isn't already out)
            if not tug['is_dispatched']:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start for this specific tugboat
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # Distance to home base for C14 (Fuel) and Horizon (C11)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            ret_travel = time_matrix[ret_key]
            
            # Basic feasibility check for a single tug (can it return home?)
            if earliest_start + task_durations[t_idx] + ret_travel > horizon:
                continue

            # Fuel calculation for this leg
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_return = ret_travel * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + fuel_to_task + fuel_service + fuel_return > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'fuel_inc': fuel_to_task + fuel_service,
                'fuel_ret': fuel_return
            })

        if not feasible_tugs: continue

        # Sort by arrival time and fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], x['fuel_inc'] / x['hp']))
        
        # Build best possible coalition
        coalition = []
        c_hp = 0.0
        c_max_arr = 0.0
        
        for ft in feasible_tugs:
            coalition.append(ft)
            c_hp += ft['hp']
            c_max_arr = max(c_max_arr, ft['arr'])
            if c_hp >= task_hp_req[t_idx] and len(coalition) <= task_max_vessels[t_idx]:
                break
        
        # Validate coalition feasibility (unified start time)
        if c_hp < task_hp_req[t_idx] or len(coalition) > task_max_vessels[t_idx]:
            continue
            
        unified_start = max(c_max_arr, task_tw_lower[t_idx])
        
        # Final safety check: Does the unified start time break fuel/horizon for anyone?
        valid_coalition = True
        total_fuel_cost = 0.0
        for member in coalition:
            ret_time = unified_start + task_durations[t_idx] + (member['fuel_ret'] / (tug_betas[member['id']] * tug_hp[member['id']]))
            if ret_time > horizon:
                valid_coalition = False; break
            if tug_states[member['id']]['fuel'] + member['fuel_inc'] + member['fuel_ret'] > tug_fuel_cap[member['id']]:
                valid_coalition = False; break
            total_fuel_cost += member['fuel_inc']

        if not valid_coalition: continue

        # Calculate regret (difference to next best available tug if first choice is removed)
        regret = 0.0
        if len(feasible_tugs) > len(coalition):
            regret = feasible_tugs[len(coalition)]['fuel_inc'] - coalition[0]['fuel_inc']

        task_candidates.append({
            'tid': tid,
            'tugs': [m['id'] for m in coalition],
            'start': unified_start,
            'fuel': total_fuel_cost,
            'regret': regret,
            'urgency': 1.0 - (task_tw_upper[t_idx] - unified_start) / horizon
        })

    if not task_candidates:
        return None, {}

    # 5. Selection with Scoring
    best_op = None
    max_score = -float('inf')
    
    for cand in task_candidates:
        # Priority: High Regret, High Urgency, Low Fuel
        score = (cand['regret'] * 0.8) + (cand['urgency'] * 12.0) - (cand['fuel'] * 0.0001)
        
        # Base Balance Bonus
        for t_id in cand['tugs']:
            if not tug_states[t_id]['is_dispatched']:
                b_id = tug_states[t_id]['b_id']
                score += 2.0 * (1.0 - base_usage[b_id] / base_caps[abs(b_id)-1])

        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=cand['tugs'],
                task_id=cand['tid'],
                start_time=cand['start']
            )

    return best_op, {}
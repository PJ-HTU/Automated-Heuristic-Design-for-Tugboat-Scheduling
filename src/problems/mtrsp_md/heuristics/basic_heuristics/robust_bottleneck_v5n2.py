from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_v5n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Dual-Bottleneck Heuristic (RDBH).
    
    Fixes feasibility issues by implementing strict look-ahead checks for fuel 
    and time, ensuring every assigned task allows for a valid return-to-base leg.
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

    # 2. Instance Context
    rsi_global = problem_state.get('Resource Slack Index', 1.0)
    bottleneck_weight = 15.0 if rsi_global < 1.0 else 8.0

    # 3. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 4. Accurate Tugboat State Tracking
    tug_states = []
    # base_usage: count how many tugboats from base b are currently active
    base_usage = {b_id: 0 for b_id in range(-1, -len(base_caps)-1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                t_idx = tid - 1
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                travel_t = time_matrix.get(travel_key, 0.0)
                curr_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service task
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                curr_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 'fuel': curr_fuel,
            'b_id': home_base, 'hp': tug_hp[k], 'is_active': len(routes[k]) > 0
        })

    # 5. Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by urgency (earliest deadline)
    candidates = sorted(uncompleted, key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    for tid in candidates[:30]: # Limit search for efficiency
        t_idx = tid - 1
        potential_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7/C8: Base Capacity Check (only if starting a new route)
            if not tug['is_active'] and base_usage[tug['b_id']] >= base_caps[abs(tug['b_id'])-1]:
                continue
            
            # C12/C13: Reachability & Time Windows
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest possible start for THIS tug
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # C4/C11/C14: Return-to-Base Safety Check (Crucial for Feasibility)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_travel_t = time_matrix[ret_key]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_travel = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_return = ret_travel_t * tug_betas[k] * tug_hp[k]
            
            # Check if this tug can complete task AND return to base within fuel and time
            if tug['fuel'] + f_service + f_travel + f_return > tug_fuel_cap[k]: continue
            if earliest_start + task_durations[t_idx] + ret_travel_t > horizon: continue
            
            potential_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_t': time_matrix[travel_key],
                'ret_t': ret_travel_t,
                'f_inc': f_service + f_travel,
                'f_ret': f_return
            })

        if not potential_tugs: continue

        # Check total HP feasibility
        if sum(t['hp'] for t in potential_tugs) < task_hp_req[t_idx]: continue
        
        # Selection: Prefer tugs that arrive early and have appropriate HP
        potential_tugs.sort(key=lambda x: (x['arr'], x['hp']))
        
        selected = []
        current_hp = 0.0
        max_required_arr = 0.0
        
        for pt in potential_tugs:
            selected.append(pt)
            current_hp += pt['hp']
            max_required_arr = max(max_required_arr, pt['arr'])
            if current_hp >= task_hp_req[t_idx] and len(selected) <= task_max_vessels[t_idx]:
                break
        
        # Re-verify constraints for the group
        if current_hp < task_hp_req[t_idx] or len(selected) > task_max_vessels[t_idx]:
            continue
            
        sync_start = max(max_required_arr, task_tw_lower[t_idx])
        
        # Double check all selected tugs can still return to base if they start at sync_start
        group_feasible = True
        for st in selected:
            if sync_start + task_durations[t_idx] + st['ret_t'] > horizon:
                group_feasible = False
                break
        if not group_feasible: continue

        # Scoring Logic
        s_urgency = (horizon - task_tw_upper[t_idx]) / horizon
        s_hp_match = 1.0 / (current_hp / task_hp_req[t_idx])
        s_efficiency = - (sum(st['travel_t'] for st in selected) / (len(selected) * horizon))
        
        total_score = (s_urgency * 10.0) + (s_hp_match * bottleneck_weight) + (s_efficiency * 5.0)
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
from src.problems.mtrsp_md.components import *
import math

def robust_coalition_fixed_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Coalition (RBC) - Fixed Version.
    Focuses on strict feasibility by simulating the full return-to-base path 
    for all coalition members before committing to an operator.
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

    # 3. Precise Tugboat State Tracking
    # We calculate current fuel and time by following the actual route exactly
    tug_states = []
    base_counts = {} # How many tugboats have departed from each base
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        b_idx = abs(b_id) - 1
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_counts[b_id] = base_counts.get(b_id, 0) + 1
            prev_node = str(b_id)
            for tid in routes[k]:
                # Travel to task
                leg_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(leg_key, 0.0)
                c_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Start time is fixed in solution
                actual_start = task_start_times[tid]
                c_time = actual_start + task_durations[tid-1]
                
                # Service fuel
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                prev_node = str(tid)
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'in_use': len(routes[k]) > 0
        })

    # 4. Search for feasible task assignment
    best_op = None
    max_score = -float('inf')
    
    # Prioritize tasks by urgency (earlier upper window)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))

    for tid in uncompleted[:15]: # Look at top candidates
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # Base Capacity check: Only if tugboat is starting its first task
            if not tug['in_use']:
                if base_counts.get(tug['b_id'], 0) >= base_caps[abs(tug['b_id'])-1]:
                    continue
            
            # Reachability
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            # Earliest this tug could start
            if arr_time > task_tw_upper[t_idx]: continue
            
            # Mandatory Return-to-Base check (Lookahead)
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            # Fuel check for this specific tug (preliminary)
            f_to = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_serv = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_ret = time_matrix[ret_key] * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_to + f_serv + f_ret > tug_fuel_cap[k]:
                continue
                
            feasible_tugs.append({
                'id': k, 'arr_time': arr_time, 'f_to': f_to, 'f_serv': f_serv, 
                'f_ret': f_ret, 'hp': tug_hp[k], 'ret_time': time_matrix[ret_key]
            })

        if not feasible_tugs: continue
        
        # Greedy Coalition Building: Sort by arrival time then efficiency
        feasible_tugs.sort(key=lambda x: (x['arr_time'], (x['f_to'] + x['f_serv'])/x['hp']))
        
        selected = []
        current_hp = 0.0
        max_coalition_arr = 0.0
        
        for ft in feasible_tugs:
            if current_hp >= task_hp_req[t_idx] and len(selected) >= 1:
                break
            if len(selected) >= task_max_vessels[t_idx]:
                break
            
            selected.append(ft)
            current_hp += ft['hp']
            max_coalition_arr = max(max_coalition_arr, ft['arr_time'])
            
        # Final feasibility verification for the whole coalition
        if current_hp < task_hp_req[t_idx]: continue
        
        final_start = max(max_coalition_arr, task_tw_lower[t_idx])
        if final_start > task_tw_upper[t_idx]: continue
        
        # Verify all selected tugs can still return to base if they start at final_start
        coalition_valid = True
        total_fuel_cost = 0.0
        for ft in selected:
            k = ft['id']
            # Wait time fuel consumption is 0 in this model, but time must be checked
            # Start + Duration + Return <= Horizon
            if final_start + task_durations[t_idx] + ft['ret_time'] > horizon:
                coalition_valid = False
                break
            # Fuel check (already checked roughly, but final_start is now concrete)
            if tug_states[k]['fuel'] + ft['f_to'] + ft['f_serv'] + ft['f_ret'] > tug_fuel_cap[k]:
                coalition_valid = False
                break
            total_fuel_cost += (ft['f_to'] + ft['f_serv'])

        if coalition_valid:
            # Scoring: Combination of HP satisfaction and efficiency
            # We want to use tugboats that "just" satisfy the HP req or are very efficient
            hp_efficiency = task_hp_req[t_idx] / current_hp
            time_slack = (task_tw_upper[t_idx] - final_start) / horizon
            
            score = (hp_efficiency * 50) + (time_slack * 30) - (total_fuel_cost * 0.001)
            
            if score > max_score:
                max_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=[s['id'] for s in selected],
                    task_id=tid,
                    start_time=final_start
                )

    return best_op, {}
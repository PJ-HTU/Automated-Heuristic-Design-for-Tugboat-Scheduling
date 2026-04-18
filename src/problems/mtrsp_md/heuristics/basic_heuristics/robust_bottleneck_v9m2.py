from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Global Bottleneck Heuristic (RGB).
    
    Fixes feasibility issues by implementing:
    1. Precise Fuel Delta: Accounts for the removal of the previous return arc.
    2. Strict Base Capacity Guarding: Ensures no base exceeds delta_b.
    3. Epsilon-buffered constraints: Prevents floating point precision violations.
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
    base_caps = problem_state['base_capacity'] # Index 0 corresponds to Base -1
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times
    EPS = 1e-7

    # 2. Identify Uncompleted Tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in task_tugboats]
    if not uncompleted:
        return None, {}

    # 3. Precise Tugboat Status and Base Load
    tug_states = []
    # base_usage tracks how many tugboats from each base are already dispatched
    base_usage = {} 
    
    for k in range(num_tugboats):
        b_id = tug_bases[k]
        if b_id not in base_usage: base_usage[b_id] = 0
        
        c_fuel, c_time, c_node = 0.0, 0.0, str(b_id)
        
        if routes[k]:
            base_usage[b_id] += 1
            prev = str(b_id)
            for tid in routes[k]:
                # Travel to task
                travel_t = time_matrix.get(f"{prev}_{tid}", 0.0)
                c_fuel += travel_t * tug_betas[k] * tug_hp[k]
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev = str(tid)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_id': b_id, 'hp': tug_hp[k], 'alpha': tug_alphas[k], 'beta': tug_betas[k],
            'fuel_cap': tug_fuel_cap[k]
        })

    # 4. Global Reachability Analysis
    task_feasibility_count = {}
    for tid in uncompleted:
        count = 0
        for tug in tug_states:
            travel_key = f"{tug['node']}_{tid}"
            if travel_key in time_matrix:
                arr_time = tug['time'] + time_matrix[travel_key]
                if arr_time <= task_tw_upper[tid-1] + EPS:
                    count += 1
        task_feasibility_count[tid] = count

    # 5. Candidate Evaluation
    best_op = None
    max_score = -float('inf')
    
    # Sort tasks by bottleneck severity (fewest feasible tugs) then urgency
    uncompleted.sort(key=lambda x: (task_feasibility_count[x], task_tw_upper[x-1]))
    
    for tid in uncompleted[:15]: # Limit search for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7 & C8: Base Capacity check (only if tugboat is starting its first task)
            if not routes[k]:
                b_idx = abs(tug['b_id']) - 1
                if base_usage[tug['b_id']] >= base_caps[b_idx]:
                    continue
            
            # Spatio-Temporal Feasibility
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            start_time = max(arr_time, task_tw_lower[t_idx])
            if start_time > task_tw_upper[t_idx] + EPS: continue
            
            # C4 & C9: Return Path to Home Base
            dest_node = num_tasks + abs(tug['b_id'])
            ret_key = f"{tid}_{dest_node}"
            if ret_key not in time_matrix: continue
            
            ret_time = time_matrix[ret_key]
            if start_time + task_durations[t_idx] + ret_time > horizon + EPS: continue
            
            # C14: Precise Fuel Check
            # Fuel = (Existing Fuel) + (Travel to Tid) + (Service Tid) + (Return from Tid)
            f_travel_new = time_matrix[travel_key] * tug['beta'] * tug['hp']
            f_service_new = task_durations[t_idx] * tug['alpha'] * tug['hp']
            f_return_new = ret_time * tug['beta'] * tug['hp']
            
            total_fuel_projected = tug['fuel'] + f_travel_new + f_service_new + f_return_new
            
            if total_fuel_projected > tug['fuel_cap'] + EPS: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug['hp'], 'arr': arr_time, 
                'travel_time': time_matrix[travel_key],
                'fuel_used': total_fuel_projected
            })

        if not feasible_tugs: continue

        # Coalition Building (C1 & C2)
        # Sort by arrival time and then efficiency
        feasible_tugs.sort(key=lambda x: (x['arr'], x['travel_time']))
        
        selected_tugs = []
        current_hp = 0.0
        max_arr = 0.0
        for ft in feasible_tugs:
            if len(selected_tugs) >= task_max_vessels[t_idx]: break
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_arr = max(max_arr, ft['arr'])
            if current_hp >= task_hp_req[t_idx] - EPS: break
            
        if current_hp < task_hp_req[t_idx] - EPS: continue
        
        # Scoring Logic
        sync_start = max(max_arr, task_tw_lower[t_idx])
        
        # Priority 1: Bottleneck tasks (higher score for lower feasibility)
        b_score = 100.0 / (task_feasibility_count[tid] + 0.5)
        # Priority 2: Urgency
        u_score = 50.0 * (1.0 - (task_tw_upper[t_idx] - sync_start) / horizon)
        # Penalty: Resource Waste
        w_penalty = (current_hp / task_hp_req[t_idx]) * 10.0

        total_score = b_score + u_score - w_penalty
        
        if total_score > max_score:
            max_score = total_score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
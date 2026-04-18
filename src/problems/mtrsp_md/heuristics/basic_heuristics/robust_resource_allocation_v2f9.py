from src.problems.mtrsp_md.components import *
import math

def robust_resource_allocation_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Allocation (RRA) Heuristic.
    
    Fixes feasibility issues by implementing rigorous look-ahead checks for fuel, 
    time windows, and base capacities. Ensures all collaborative tugboats can 
    successfully return to their specific home bases after service.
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

    # 3. Calculate Current Tugboat States (Rigorous)
    # Track current node, time, fuel consumed, and base usage
    tug_states = []
    base_usage = {b_idx: 0 for b_idx in range(1, len(base_caps) + 1)} # 1-indexed for base indices
    
    for k in range(num_tugboats):
        b_idx = abs(tug_bases[k]) # tug_bases are -1, -2...
        home_origin = tug_bases[k]
        
        c_fuel = 0.0
        c_time = 0.0
        c_node = home_origin
        
        if routes[k]:
            base_usage[b_idx] += 1
            prev_node = home_origin
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                dist_time = time_matrix.get(travel_key, 0.0)
                c_fuel += dist_time * tug_betas[k] * tug_hp[k]
                
                # Service
                c_fuel += task_durations[tid-1] * tug_alphas[k] * tug_hp[k]
                c_time = task_start_times[tid] + task_durations[tid-1]
                prev_node = tid
            c_node = prev_node
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 'fuel': c_fuel,
            'b_idx': b_idx, 'home_origin': home_origin
        })

    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (earliest deadline first)
    uncompleted.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in uncompleted:
        t_idx = tid - 1
        feasible_tugs = []
        
        for tug in tug_states:
            k = tug['id']
            # C7: Base Capacity Constraint (only if starting a new route)
            if not routes[k] and base_usage[tug['b_idx']] >= base_caps[tug['b_idx']-1]:
                continue
            
            # C12/C13: Time Propagation
            travel_key = f"{tug['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = tug['time'] + time_matrix[travel_key]
            earliest_start = max(arr_time, task_tw_lower[t_idx])
            
            # C10: Latest Start Time
            if earliest_start > task_tw_upper[t_idx]: continue
            
            # C11 & C4: Can return to home base within horizon?
            # Return node for base b is num_tasks - b
            home_dest = num_tasks - tug['home_origin']
            return_key = f"{tid}_{home_dest}"
            if return_key not in time_matrix: continue
            
            finish_time = earliest_start + task_durations[t_idx]
            if finish_time + time_matrix[return_key] > horizon: continue
            
            # C14: Fuel Consumption (Total = current + travel_to + service + return_to_base)
            f_to = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            f_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            f_return = time_matrix[return_key] * tug_betas[k] * tug_hp[k]
            
            if tug['fuel'] + f_to + f_service + f_return > tug_fuel_cap[k]:
                continue
            
            feasible_tugs.append({
                'id': k, 
                'hp': tug_hp[k], 
                'arr': arr_time,
                'fuel_inc': f_to + f_service, # increase if we add this task
                'travel_time': time_matrix[travel_key]
            })

        # Check if requirements (C1, C2) can be met
        if not feasible_tugs: continue
        
        # Sort feasible tugs by efficiency (HP per travel time)
        feasible_tugs.sort(key=lambda x: (x['travel_time'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        max_required_arr = 0.0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft)
            current_hp += ft['hp']
            max_required_arr = max(max_required_arr, ft['arr'])
            
            if current_hp >= task_hp_req[t_idx]:
                break
        
        # Validate selection
        if current_hp < task_hp_req[t_idx] or len(selected_tugs) > task_max_vessels[t_idx]:
            continue
            
        # Final synchronization check
        sync_start = max(max_required_arr, task_tw_lower[t_idx])
        if sync_start > task_tw_upper[t_idx]:
            continue

        # Scoring: Priority to urgency and minimizing travel waste
        urgency = 1.0 / (task_tw_upper[t_idx] - sync_start + 1.0)
        travel_cost = sum(t['travel_time'] for t in selected_tugs)
        
        # Penalize using more tugboats than necessary
        coordination_penalty = (len(selected_tugs) - 1) * 10.0
        
        score = (urgency * 1000.0) - travel_cost - coordination_penalty
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=tid,
                start_time=sync_start
            )

    return best_op, {}
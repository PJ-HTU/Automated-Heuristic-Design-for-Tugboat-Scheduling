from src.problems.mtrsp_md.components import *
import math

def robust_bottleneck_allocator_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Bottleneck Allocator (RBA).
    
    Fixes feasibility by:
    1. Comprehensive state simulation for each tugboat (cumulative fuel and time).
    2. Strict base capacity enforcement considering the current step's assignments.
    3. Precise return-to-base path validation for fuel and planning horizon.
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

    # 3. Precise Tugboat State Simulation
    # Calculate current fuel, current time, and current node for every tugboat
    tug_states = []
    base_usage = {} # Track how many tugs from each base are already dispatched
    
    for k in range(num_tugboats):
        home_base = tug_bases[k] # e.g., -1
        if home_base not in base_usage: base_usage[home_base] = 0
        
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = str(home_base)
        
        if routes[k]:
            base_usage[home_base] += 1
            prev_node = str(home_base)
            for tid in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{tid}"
                t_travel = time_matrix.get(travel_key, 0.0)
                curr_fuel += t_travel * tug_betas[k] * tug_hp[k]
                
                # Perform task
                t_start = task_start_times[tid]
                t_dur = task_durations[tid-1]
                curr_fuel += t_dur * tug_alphas[k] * tug_hp[k]
                
                curr_time = t_start + t_dur
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel': curr_fuel, 'base': home_base, 'in_use': len(routes[k]) > 0
        })

    # 4. Evaluation Loop
    best_op = None
    max_score = -float('inf')
    
    # Sort uncompleted tasks by urgency (Time Window end)
    uncompleted.sort(key=lambda x: (task_tw_upper[x-1], task_hp_req[x-1]))
    
    for tid in uncompleted[:20]: # Check top 20 candidates for efficiency
        t_idx = tid - 1
        feasible_tugs = []
        
        for state in tug_states:
            k = state['id']
            b_idx = abs(state['base']) - 1
            
            # C7/C8: Base Capacity Check (if tug is starting its first task)
            if not state['in_use']:
                if base_usage[state['base']] >= base_caps[b_idx]:
                    continue
            
            # C12/C13: Reachability and Time Window
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[travel_key]
            # Earliest possible start is max(arrival, window_open)
            possible_start = max(arr_time, task_tw_lower[t_idx])
            
            # Latest possible start is window_close
            if possible_start > task_tw_upper[t_idx]: continue
            
            # C11 & Return Path: Must be able to return to home base within horizon
            # Destination node mapping: n - b (where b is negative)
            dest_node = num_tasks + abs(state['base'])
            return_key = f"{tid}_{dest_node}"
            if return_key not in time_matrix: continue
            
            finish_time = possible_start + task_durations[t_idx]
            total_time_with_return = finish_time + time_matrix[return_key]
            if total_time_with_return > horizon: continue
            
            # C14: Fuel Capacity Check
            added_fuel = (time_matrix[travel_key] * tug_betas[k] * tug_hp[k]) + \
                         (task_durations[t_idx] * tug_alphas[k] * tug_hp[k]) + \
                         (time_matrix[return_key] * tug_betas[k] * tug_hp[k])
            
            if state['fuel'] + added_fuel > tug_fuel_cap[k]: continue
            
            feasible_tugs.append({
                'id': k, 'hp': tug_hp[k], 'arr': arr_time, 
                'dist': time_matrix[travel_key], 'is_new': not state['in_use']
            })

        # Collaborative Check (C1, C2)
        if not feasible_tugs: continue
        
        # Sort tugs to minimize travel and favor tugs already out (saving base capacity)
        feasible_tugs.sort(key=lambda x: (not x['is_new'], x['dist'], x['hp']))
        
        selected_ids = []
        total_hp = 0.0
        required_hp = task_hp_req[t_idx]
        max_vessels = task_max_vessels[t_idx]
        actual_start = task_tw_lower[t_idx]
        
        for ft in feasible_tugs:
            selected_ids.append(ft['id'])
            total_hp += ft['hp']
            actual_start = max(actual_start, ft['arr'])
            
            if total_hp >= required_hp: break
            if len(selected_ids) >= max_vessels: break
            
        if total_hp < required_hp: continue
        if actual_start > task_tw_upper[t_idx]: continue

        # Scoring: Priority to Urgency and Efficiency
        urgency = 1.0 / (task_tw_upper[t_idx] - actual_start + 0.1)
        hp_efficiency = required_hp / total_hp
        
        # Penalty for using new tugs when base capacity is tight
        base_penalty = 0
        for sid in selected_ids:
            if not tug_states[sid]['in_use']:
                b_val = tug_states[sid]['base']
                base_penalty += (base_usage[b_val] / base_caps[abs(b_val)-1])

        score = (urgency * 100) + (hp_efficiency * 50) - (base_penalty * 20)
        
        if score > max_score:
            max_score = score
            best_op = AppendTaskOperator(
                tugboat_ids=selected_ids,
                task_id=tid,
                start_time=float(actual_start)
            )

    return best_op, {}
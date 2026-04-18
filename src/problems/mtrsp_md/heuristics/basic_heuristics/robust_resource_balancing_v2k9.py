from src.problems.mtrsp_md.components import *
import math

def robust_resource_balancing_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource Balancing Heuristic (RRBH)
    
    Fixes feasibility issues by:
    1. Precise state projection: Re-calculating fuel and time from the actual route.
    2. Global Base Capacity Check: Correctly accounting for dispatched tugboats.
    3. Coalition Synchronization: Ensuring all tugboats in a team meet the same start time.
    4. Safety Buffers: Using small epsilons for floating point comparisons.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_time_window_lower = problem_state['task_time_window_lower']
    task_time_window_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_horsepower = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    tugboat_horsepower = problem_state['tugboat_horsepower']
    tugboat_fuel_capacity = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    routes = current_solution.routes
    task_tugboats = current_solution.task_tugboats
    task_start_times = current_solution.task_start_times
    
    EPS = 1e-6

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted_tasks_ids:
        return None, {}

    # 3. Calculate Accurate Tugboat States and Base Usage
    tug_states = []
    # Base indexing: base_id is -1, -2... base_idx is 0, 1...
    # Constraint C7/C8: Base b can dispatch at most delta_b tugboats.
    base_dispatch_count = {idx: 0 for idx in range(len(base_capacity))}
    
    for k in range(num_tugboats):
        base_id = tugboat_base_assignment[k]
        base_idx = abs(base_id) - 1
        
        accumulated_fuel = 0.0
        current_time = 0.0
        current_node = str(base_id)
        
        if routes[k]:
            base_dispatch_count[base_idx] += 1
            prev_node = str(base_id)
            for t_id in routes[k]:
                # Travel to task
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                accumulated_fuel += t_travel * tugboat_beta[k] * tugboat_horsepower[k]
                
                # Start time of task (must be consistent with tau_s)
                t_start = task_start_times[t_id]
                s_dur = task_service_time[t_id - 1]
                
                # Fuel during service
                accumulated_fuel += s_dur * tugboat_alpha[k] * tugboat_horsepower[k]
                current_time = t_start + s_dur
                prev_node = str(t_id)
            current_node = prev_node
            
        tug_states.append({
            'k': k,
            'node': current_node,
            'time': current_time,
            'used_fuel': accumulated_fuel,
            'base_id': base_id,
            'base_idx': base_idx,
            'hp': tugboat_horsepower[k],
            'is_idle': (len(routes[k]) == 0)
        })

    # 4. Selection Logic
    best_proposal = None
    best_score = -float('inf')
    
    # Sort tasks by deadline and duration (Heuristic: Smallest Slack first)
    uncompleted_tasks_ids.sort(key=lambda t: task_time_window_upper[t-1])
    
    for task_id in uncompleted_tasks_ids[:30]: # Limit pool for efficiency
        t_idx = task_id - 1
        req_hp = task_min_horsepower[t_idx]
        max_tugs = task_max_tugs[t_idx]
        t_win_open = task_time_window_lower[t_idx]
        t_win_close = task_time_window_upper[t_idx]
        t_dur = task_service_time[t_idx]
        
        potential_tugs = []
        for tug in tug_states:
            k = tug['k']
            
            # C7: Base Capacity Check (only if starting from base)
            if tug['is_idle'] and base_dispatch_count[tug['base_idx']] >= base_capacity[tug['base_idx']]:
                continue
            
            # C12/C13: Travel and Time Propagation
            travel_key = f"{tug['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            dist_time = time_matrix[travel_key]
            
            arrival_at_task = tug['time'] + dist_time
            earliest_start = max(arrival_at_task, t_win_open)
            
            # C10: Check if arrival is within time window
            if earliest_start > t_win_close + EPS: continue
            
            # C4/C14: Return to Base and Fuel Check
            base_dest_node = num_tasks + abs(tug['base_id'])
            return_key = f"{task_id}_{base_dest_node}"
            if return_key not in time_matrix: continue
            return_time = time_matrix[return_key]
            
            # C11: Planning horizon check
            if earliest_start + t_dur + return_time > planning_horizon + EPS: continue
            
            # Fuel calc
            f_to = dist_time * tugboat_beta[k] * tug['hp']
            f_srv = t_dur * tugboat_alpha[k] * tug['hp']
            f_back = return_time * tugboat_beta[k] * tug['hp']
            total_f_needed = f_to + f_srv + f_back
            
            if tug['used_fuel'] + total_f_needed > tugboat_fuel_capacity[k] + EPS:
                continue
                
            potential_tugs.append({
                'k': k,
                'hp': tug['hp'],
                'ready': earliest_start,
                'cost': f_to + f_srv,
                'dist': dist_time
            })
            
        if not potential_tugs: continue
        
        # Sort potential tugs by (ready_time, cost) to prioritize temporal feasibility
        potential_tugs.sort(key=lambda x: (x['ready'], x['cost']))
        
        # Try to build a coalition
        selected_k = []
        coalition_hp = 0.0
        coalition_ready = 0.0
        coalition_fuel_cost = 0.0
        
        for p_tug in potential_tugs:
            selected_k.append(p_tug['k'])
            coalition_hp += p_tug['hp']
            coalition_ready = max(coalition_ready, p_tug['ready'])
            coalition_fuel_cost += p_tug['cost']
            
            if coalition_hp >= req_hp - EPS:
                break
            if len(selected_k) >= max_tugs:
                break
                
        # Final feasibility check for the coalition
        if coalition_hp < req_hp - EPS: continue
        if coalition_ready > t_win_close + EPS: continue
        
        # Scoring: Priority to tasks with tight windows and low fuel impact
        urgency = 1.0 / (t_win_close - t_win_open + 1.0)
        efficiency = 1.0 / (coalition_fuel_cost + 1.0)
        score = (urgency * 100) + (efficiency * 10)
        
        if score > best_score:
            best_score = score
            best_proposal = AppendTaskOperator(
                tugboat_ids=selected_k,
                task_id=task_id,
                start_time=coalition_ready
            )

    return best_proposal, {}
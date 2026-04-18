from src.problems.mtrsp_md.components import *
import math

def regret_based_priority_v2_f8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Regret-Based Priority Heuristic with Strict Feasibility Checking.
    Focuses on identifying tasks that are difficult to satisfy and ensures
    all MTRSP-MB constraints are met.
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

    # 3. Precise Tugboat State Calculation
    # We must know exactly where each tug is, its fuel spent, and current time.
    tug_states = []
    base_usage = {} # How many tugs from each base are already dispatched
    
    for k in range(num_tugboats):
        home_base = tug_bases[k]
        if home_base not in base_usage: base_usage[home_base] = 0
        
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
                dist_time = time_matrix.get(travel_key, 0.0)
                curr_fuel += dist_time * tug_betas[k] * tug_hp[k]
                # Service
                curr_fuel += task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
                # Time update (use actual scheduled start time)
                curr_time = task_start_times[tid] + task_durations[t_idx]
                prev_node = str(tid)
            curr_node = prev_node
            
        tug_states.append({
            'id': k, 'node': curr_node, 'time': curr_time, 
            'fuel_spent': curr_fuel, 'base': home_base, 'hp': tug_hp[k]
        })

    # 4. Evaluate Feasible Coalitions for each Task
    task_candidates = []
    EPS = 1e-6

    for tid in uncompleted:
        t_idx = tid - 1
        feasible_for_task = []
        
        for state in tug_states:
            k = state['id']
            b = state['base']
            
            # Constraint: Base Capacity (C7)
            # If boat is at base, check if base can send more
            if not routes[k]:
                if base_usage.get(b, 0) >= base_caps[abs(b)-1]:
                    continue
            
            # Constraint: Reachability & Time Window (C10, C12, C13)
            travel_key = f"{state['node']}_{tid}"
            if travel_key not in time_matrix: continue
            
            arrival_time = state['time'] + time_matrix[travel_key]
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx] + EPS: continue
            if start_time + task_durations[t_idx] > horizon + EPS: continue
            
            # Constraint: Fuel & Return Trip (C4, C14)
            return_node = num_tasks + abs(b)
            return_key = f"{tid}_{return_node}"
            if return_key not in time_matrix: continue
            
            fuel_to_task = time_matrix[travel_key] * tug_betas[k] * tug_hp[k]
            fuel_service = task_durations[t_idx] * tug_alphas[k] * tug_hp[k]
            fuel_to_base = time_matrix[return_key] * tug_betas[k] * tug_hp[k]
            
            total_projected_fuel = state['fuel_spent'] + fuel_to_task + fuel_service + fuel_to_base
            if total_projected_fuel > tug_fuel_cap[k] + EPS: continue
            
            feasible_for_task.append({
                'id': k, 'start': start_time, 'cost': fuel_to_task + fuel_service, 'hp': state['hp']
            })
            
        if not feasible_for_task: continue
        
        # Try to form the best coalition greedily
        feasible_for_task.sort(key=lambda x: (x['start'], x['cost']))
        
        coalition = []
        c_hp = 0.0
        c_start = 0.0
        c_cost = 0.0
        
        for f_tug in feasible_for_task:
            if len(coalition) >= task_max_vessels[t_idx]: break
            coalition.append(f_tug['id'])
            c_hp += f_tug['hp']
            c_start = max(c_start, f_tug['start'])
            c_cost += f_tug['cost']
            if c_hp >= task_hp_req[t_idx] - EPS: break
            
        if c_hp >= task_hp_req[t_idx] - EPS:
            # Simple Regret: difference between earliest start and latest allowed
            urgency = 1.0 / (task_tw_upper[t_idx] - c_start + 0.5)
            # Penalty for using many tugs
            resource_cost = len(coalition) * 50.0 
            
            score = urgency * 1000.0 - c_cost * 0.01 - resource_cost
            
            task_candidates.append({
                'op': AppendTaskOperator(tugboat_ids=coalition, task_id=tid, start_time=c_start),
                'score': score
            })

    if not task_candidates:
        return None, {}

    # Sort by score descending
    task_candidates.sort(key=lambda x: x['score'], reverse=True)
    return task_candidates[0]['op'], {}
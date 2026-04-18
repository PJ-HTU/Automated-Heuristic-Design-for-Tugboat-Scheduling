from src.problems.mtrsp_md.components import *
import math
from itertools import combinations

def robust_resource_allocation_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Robust Resource-Allocation Heuristic (RRAH) - Version v2f8
    
    Fixes feasibility by:
    1. Strict cumulative fuel tracking (including return-to-base leg).
    2. Precise base departure capacity enforcement (Constraint C7).
    3. Proper time propagation considering both task duration and travel.
    """
    
    # 1. Extract Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_low = problem_state['task_time_window_lower']
    task_tw_up = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_vessels = problem_state['task_max_tugs']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    routes = current_sol.routes
    task_tugboats = current_sol.task_tugboats
    task_start_times = current_sol.task_start_times

    # 2. Identify Uncompleted Tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_ids = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_ids:
        return None, {}

    # 3. Calculate Accurate Tugboat States
    # We must ensure that adding a task doesn't violate fuel or time even after returning to base.
    tug_states = []
    base_dispatch_count = {} # Track how many tugs have left each base
    
    for k in range(num_tugboats):
        b_id = tug_base_map[k]
        if b_id not in base_dispatch_count:
            base_dispatch_count[b_id] = 0
            
        c_fuel = 0.0
        c_time = 0.0
        c_node = str(b_id)
        
        if routes[k]:
            base_dispatch_count[b_id] += 1
            prev = str(b_id)
            for t_id in routes[k]:
                # Fuel: Travel to task + Service
                travel_key = f"{prev}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                c_fuel += (t_travel * tug_beta[k] + task_dur[t_id-1] * tug_alpha[k]) * tug_hp[k]
                c_time = task_start_times[t_id] + task_dur[t_id-1]
                prev = str(t_id)
            c_node = prev
            
        tug_states.append({
            'id': k, 'node': c_node, 'time': c_time, 
            'used_fuel': c_fuel, 'base_id': b_id, 
            'hp': tug_hp[k], 'active': len(routes[k]) > 0
        })

    # 4. Evaluate Candidates
    # Sort tasks by deadline and then by HP requirement
    uncompleted_ids.sort(key=lambda x: (task_tw_up[x-1], task_hp_req[x-1]))
    
    best_op = None
    max_priority = -float('inf')

    # To maintain efficiency, we look at a subset of urgent tasks
    for task_id in uncompleted_ids[:20]:
        t_idx = task_id - 1
        win_min, win_max = task_tw_low[t_idx], task_tw_up[t_idx]
        dur = task_dur[t_idx]
        req_hp = task_hp_req[t_idx]
        
        feasible_tugs = []
        for state in tug_states:
            k = state['id']
            b_id = state['base_id']
            
            # Constraint C7 & C8: Base Capacity
            if not state['active']:
                # If tugboat is starting fresh, check if base has capacity
                if base_dispatch_count[b_id] >= base_cap[abs(b_id)-1]:
                    continue
            
            # Time Propagation (C12, C13)
            travel_key = f"{state['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arr_time = state['time'] + time_matrix[travel_key]
            start_t = max(arr_time, win_min)
            
            if start_t > win_max: continue
            if start_t + dur > planning_horizon: continue
            
            # Fuel & Return Home (C4, C14)
            # Must be able to return to home base after this task
            b_dest = num_tasks + abs(b_id)
            return_key = f"{task_id}_{b_dest}"
            if return_key not in time_matrix: continue
            
            fuel_to_task = time_matrix[travel_key] * tug_beta[k] * tug_hp[k]
            fuel_service = dur * tug_alpha[k] * tug_hp[k]
            fuel_back = time_matrix[return_key] * tug_beta[k] * tug_hp[k]
            
            total_potential_fuel = state['used_fuel'] + fuel_to_task + fuel_service + fuel_back
            
            if total_potential_fuel <= tug_fuel_cap[k]:
                feasible_tugs.append({
                    'id': k, 'hp': state['hp'], 'start': start_t,
                    'cost': fuel_to_task + fuel_service,
                    'dist': time_matrix[travel_key]
                })
        
        if not feasible_tugs: continue
        
        # Try to form a coalition
        # Sort by arrival time then fuel efficiency
        feasible_tugs.sort(key=lambda x: (x['start'], x['cost']))
        
        current_hp = 0
        selected_tugs = []
        latest_start = 0
        
        for ft in feasible_tugs:
            selected_tugs.append(ft['id'])
            current_hp += ft['hp']
            latest_start = max(latest_start, ft['start'])
            
            if current_hp >= req_hp:
                # We found a valid group
                if len(selected_tugs) <= task_max_vessels[t_idx]:
                    # Calculate a priority score (lower cost, higher urgency)
                    # Penalty for uncompleted tasks is high, so focus on completing them
                    urg_factor = 1.0 / (win_max - win_min + 0.1)
                    cost_factor = sum(ft['cost'] for ft in feasible_tugs if ft['id'] in selected_tugs)
                    
                    # Heuristic score: higher is better
                    score = (1000 * urg_factor) - (0.01 * cost_factor) - (10 * len(selected_tugs))
                    
                    if score > max_priority:
                        max_priority = score
                        best_op = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_start
                        )
                break # Move to next task evaluation
                
    return best_op, {}
import math
from typing import List, Dict, Union, Tuple

def regret_insertion_robust_v9m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Robust Regret-Based Insertion Heuristic for MTRSP-MB.
    Fixes feasibility issues by strictly validating fuel, time windows, 
    and base capacities during the coalition building process.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Reconstruct Current State of Tugboats (Crucial for Feasibility)
    # We calculate the exact fuel and time consumed by current routes
    tug_current_states = []
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        curr_fuel = 0.0
        curr_time = 0.0
        curr_node = home_base
        
        if route:
            base_usage[home_base] += 1
            prev_node = home_base
            for node in route:
                # Transit from prev to task entrance
                tk = f"{prev_node}_{node}"
                transit_t = time_matrix.get(tk, 0.0)
                curr_fuel += transit_t * tug_beta[k] * tug_hp[k]
                
                # Task Service
                curr_fuel += service_time[node-1] * tug_alpha[k] * tug_hp[k]
                # Task start time is fixed in current solution
                curr_time = current_sol.task_start_times[node] + service_time[node-1]
                prev_node = node
            curr_node = route[-1]
        
        tug_current_states.append({
            'id': k, 'last_node': curr_node, 'available_time': curr_time, 
            'consumed_fuel': curr_fuel, 'base': home_base, 'hp': tug_hp[k]
        })

    # 3. Evaluate Potential Assignments
    task_candidates = []
    # Limit evaluation for performance, but prioritize by urgency
    uncompleted.sort(key=lambda x: tw_upper[x-1])
    eval_limit = min(len(uncompleted), 20)
    
    for task_id in uncompleted[:eval_limit]:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        
        feasible_tugs_for_task = []
        for state in tug_current_states:
            k = state['id']
            home_base = state['base']
            
            # Constraint: Base departure capacity (only if tug is starting fresh)
            if not current_sol.routes[k] and base_usage[home_base] >= base_cap[abs(home_base) - 1]:
                continue
            
            # 1. Travel to Task
            travel_key = f"{state['last_node']}_{task_id}"
            if travel_key not in time_matrix: continue
            travel_time = time_matrix[travel_key]
            
            # 2. Start Time and Time Window
            arrival_time = state['available_time'] + travel_time
            actual_start = max(arrival_time, tw_lower[t_idx])
            if actual_start > tw_upper[t_idx]: continue
            
            # 3. Return to Base (Must be feasible AFTER this task)
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            if return_key not in time_matrix: continue
            return_time = time_matrix[return_key]
            
            finish_time = actual_start + service_time[t_idx]
            if finish_time + return_time > planning_horizon: continue
            
            # 4. Fuel Check
            fuel_to_task = travel_time * tug_beta[k] * tug_hp[k]
            fuel_service = service_time[t_idx] * tug_alpha[k] * tug_hp[k]
            fuel_return = return_time * tug_beta[k] * tug_hp[k]
            
            total_fuel_needed = state['consumed_fuel'] + fuel_to_task + fuel_service + fuel_return
            if total_fuel_needed > tug_fuel_cap[k]: continue
            
            # If all checks pass, tug is feasible
            feasible_tugs_for_task.append({
                'id': k, 'hp': state['hp'], 'earliest_start': actual_start,
                'cost_inc': fuel_to_task + fuel_service
            })
            
        if not feasible_tugs_for_task: continue
        
        # Sort tugs by earliest start time then cost
        feasible_tugs_for_task.sort(key=lambda x: (x['earliest_start'], x['cost_inc']))
        
        # Build potential coalitions
        coalitions = []
        for i in range(len(feasible_tugs_for_task)):
            subset = []
            current_hp = 0
            max_start = 0
            total_cost = 0
            
            # Try building a coalition starting with tug i
            for j in range(i, len(feasible_tugs_for_task)):
                t = feasible_tugs_for_task[j]
                subset.append(t['id'])
                current_hp += t['hp']
                max_start = max(max_start, t['earliest_start'])
                total_cost += t['cost_inc']
                
                if current_hp >= req_hp:
                    if len(subset) <= task_max_tugs[t_idx] and max_start <= tw_upper[t_idx]:
                        coalitions.append({
                            'tugs': subset[:],
                            'start': max_start,
                            'score': total_cost + (max_start * 10.0) # Penalty for later starts
                        })
                    break
        
        if coalitions:
            coalitions.sort(key=lambda x: x['score'])
            best = coalitions[0]
            # Regret = Score difference between best and second best coalition
            regret = coalitions[1]['score'] - best['score'] if len(coalitions) > 1 else 500.0
            
            task_candidates.append({
                'task_id': task_id,
                'op': AppendTaskOperator(best['tugs'], task_id, best['start']),
                'regret': regret
            })

    # 4. Select task with highest regret
    if task_candidates:
        task_candidates.sort(key=lambda x: x['regret'], reverse=True)
        return task_candidates[0]['op'], algorithm_data

    return None, algorithm_data
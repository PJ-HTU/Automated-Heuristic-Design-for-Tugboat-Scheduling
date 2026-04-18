import random
from typing import List, Dict, Union, Tuple

def robust_synergy_balancing_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved greedy heuristic with strict feasibility checks for fuel, 
    timing, and base capacity.
    """
    
    # 1. Extract problem data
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
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    routes = solution.routes
    task_tugboats = solution.task_tugboats
    task_start_times = solution.task_start_times
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current base utilization and current tugboat fuel consumption
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    tug_current_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = routes[k]
        if not route:
            continue
        
        b_id = tug_base_map[k]
        base_usage[b_id] += 1
        
        # Calculate fuel used so far
        curr_f = 0.0
        prev_node = str(b_id)
        for t_id in route:
            # Transit to task
            travel_key = f"{prev_node}_{t_id}"
            t_travel = time_matrix.get(travel_key, 0.0)
            curr_f += t_travel * tug_beta[k] * tug_hp[k]
            # Service
            curr_f += service_time[t_id-1] * tug_alpha[k] * tug_hp[k]
            prev_node = str(t_id)
        tug_current_fuel[k] = curr_f

    # 4. Scoring: Priority to tight windows and high HP
    def get_task_score(t_id):
        idx = t_id - 1
        window_size = tw_upper[idx] - tw_lower[idx]
        return (window_size / (planning_horizon + 1e-6)) - (task_min_hp[idx] / 10000.0)

    uncompleted_tasks.sort(key=get_task_score)

    # 5. Greedy Search
    for task_id in uncompleted_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_v = task_max_tugs[idx]
        
        candidates = []
        for k in range(num_tugboats):
            route = routes[k]
            b_id = tug_base_map[k]
            
            # Base capacity check
            if not route and base_usage[b_id] >= base_cap[abs(b_id)-1]:
                continue
                
            # Time calculation
            if not route:
                last_node = str(b_id)
                avail_time = 0.0
            else:
                last_node = str(route[-1])
                avail_time = task_start_times[route[-1]] + service_time[route[-1]-1]
            
            travel_key = f"{last_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = avail_time + time_matrix[travel_key]
            earliest_task_start = max(arrival_time, tw_lower[idx])
            
            if earliest_task_start <= tw_upper[idx]:
                # Pre-calculate mandatory return fuel and time
                # Return node: num_tasks + abs(b_id)
                ret_node = str(num_tasks + abs(b_id))
                ret_key = f"{task_id}_{ret_node}"
                if ret_key not in time_matrix: continue
                
                t_return = time_matrix[ret_key]
                
                # Check if return is possible within planning horizon
                if earliest_task_start + service_time[idx] + t_return > planning_horizon:
                    continue
                
                # Calculate fuel for this specific step
                step_fuel = (time_matrix[travel_key] * tug_beta[k] * tug_hp[k] + 
                             service_time[idx] * tug_alpha[k] * tug_hp[k] +
                             t_return * tug_beta[k] * tug_hp[k])
                
                # We subtract previous return fuel if it exists (since we are extending)
                # but to be safe/simple, we check: current_fuel + step_fuel <= capacity
                if tug_current_fuel[k] + step_fuel <= tug_fuel_cap[k]:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'earliest_start': earliest_task_start,
                        'hp': tug_hp[k],
                        'fuel_needed': step_fuel
                    })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        selected_tugs = []
        group_hp = 0.0
        # The task starts when the LAST tugboat in the synergy group arrives
        actual_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            group_hp += cand['hp']
            actual_start_time = max(actual_start_time, cand['earliest_start'])
            
            if group_hp >= req_hp:
                break
            if len(selected_tugs) >= max_v:
                break
        
        if group_hp >= req_hp:
            # Final Feasibility check for the group with the synchronized start time
            is_feasible = True
            for t_id in selected_tugs:
                # Re-check fuel and time with the synchronized start
                # (Start time might have been pushed later by a slow tugboat)
                ret_node = str(num_tasks + abs(tug_base_map[t_id]))
                t_ret = time_matrix[f"{task_id}_{ret_node}"]
                if actual_start_time + service_time[idx] + t_ret > planning_horizon:
                    is_feasible = False
                    break
            
            if is_feasible:
                from .operators import AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=actual_start_time
                ), algorithm_data

    return None, algorithm_data
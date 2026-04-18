import math
from typing import List, Dict, Union, Tuple

def greedy_collaborative_feasible_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Greedy Heuristic with rigorous feasibility checks for MTRSP-MB.
    Ensures Fuel, Base Capacity, and Planning Horizon constraints are met.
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
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # 2. Track Base Usage (Constraint C7: Base Departure Capacity)
    # Map base indices (-1, -2...) to 0-based index for capacity list
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k in range(num_tugboats):
        if current_sol.routes[k]:
            base_usage[tug_base[k]] += 1

    # 3. Task Priority: Earliest Deadline and HP Severity
    def get_task_priority(t_id):
        idx = t_id - 1
        return (tw_upper[idx], task_min_hp[idx])

    uncompleted.sort(key=get_task_priority)
    
    for task_id in uncompleted:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base[k]
            hp_k = tug_hp[k]
            route = current_sol.routes[k]
            
            # Check Base Capacity if this is the first task for the tugboat
            if not route and base_usage[base_id] >= base_cap[abs(base_id) - 1]:
                continue
            
            # Calculate current state (location, time, fuel used)
            curr_fuel = 0.0
            if not route:
                curr_node = base_id
                curr_time = 0.0
            else:
                # Reconstruct fuel and time for existing route
                prev_node = base_id
                curr_t = 0.0
                for node in route:
                    # Transit to node
                    travel_key = f"{prev_node}_{node}"
                    transit_time = time_matrix.get(travel_key, 0.0)
                    curr_fuel += transit_time * tug_beta[k] * hp_k
                    # Service at node
                    curr_fuel += service_time[node-1] * tug_alpha[k] * hp_k
                    curr_t = current_sol.task_start_times[node] + service_time[node-1]
                    prev_node = node
                curr_node = route[-1]
                curr_time = curr_t

            # Feasibility Check: Transit to new task
            travel_to_task_key = f"{curr_node}_{task_id}"
            if travel_to_task_key not in time_matrix: continue
            
            transit_time = time_matrix[travel_to_task_key]
            arrival_at_task = curr_time + transit_time
            start_at_task = max(arrival_at_task, tw_lower[t_idx])
            
            if start_at_task > tw_upper[t_idx]: continue
            
            # Feasibility Check: Return to base (C4, C11, C14)
            # End node for base b is num_tasks + abs(b)
            base_dest_node = num_tasks + abs(base_id)
            travel_back_key = f"{task_id}_{base_dest_node}"
            if travel_back_key not in time_matrix: continue
            
            return_transit_time = time_matrix[travel_back_key]
            finish_time = start_at_task + service_time[t_idx]
            back_at_base_time = finish_time + return_transit_time
            
            if back_at_base_time > planning_horizon: continue
            
            # Fuel Check
            fuel_needed = (transit_time * tug_beta[k] * hp_k) + \
                          (service_time[t_idx] * tug_alpha[k] * hp_k) + \
                          (return_transit_time * tug_beta[k] * hp_k)
            
            if curr_fuel + fuel_needed > tug_fuel_cap[k]: continue
            
            candidates.append({
                'id': k,
                'start_time': start_at_task,
                'hp': hp_k,
                'arrival': arrival_at_task
            })

        # 4. Collaborative Assignment
        if candidates:
            # Sort by arrival time to minimize waiting
            candidates.sort(key=lambda x: x['arrival'])
            
            selected_tugs = []
            total_hp = 0.0
            latest_start = 0.0
            
            for cand in candidates:
                selected_tugs.append(cand['id'])
                total_hp += cand['hp']
                latest_start = max(latest_start, cand['start_time'])
                
                if total_hp >= req_hp:
                    break
                if len(selected_tugs) >= max_tugs:
                    break
            
            if total_hp >= req_hp and len(selected_tugs) <= max_tugs:
                # One final check: can all selected tugs start at 'latest_start'?
                # (Re-check fuel/time for the potentially delayed start)
                possible = True
                for t_id in selected_tugs:
                    base_dest_node = num_tasks + abs(tug_base[t_id])
                    ret_time = time_matrix[f"{task_id}_{base_dest_node}"]
                    if latest_start + service_time[t_idx] + ret_time > planning_horizon:
                        possible = False
                        break
                
                if possible and latest_start <= tw_upper[t_idx]:
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_start
                    ), algorithm_data

    return None, algorithm_data
import math
from typing import List, Dict, Union, Tuple

def robust_synergy_greedy_v8m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic with strict feasibility look-ahead for MTRSP-MB.
    Ensures Fuel, Base Capacity, and Time Window constraints are met for all assignments.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    current_sol = problem_state['current_solution']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state.get('planning_horizon', 24.0)
    
    routes = current_sol.routes
    task_start_times = current_sol.task_start_times
    tug_base_map = current_sol.tugboat_base_assignment # List where index k is base id (-1, -2...)
    
    # Pre-calculate base usage for C7 (Base Capacity)
    base_usage = {} # base_id -> count
    for k, route in enumerate(routes):
        if len(route) > 0:
            b_id = tug_base_map[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Sort tasks by priority: Earliest deadline first
    uncompleted_tasks.sort(key=lambda x: (problem_state['task_time_window_lower'][x-1], 
                                          problem_state['task_time_window_upper'][x-1]))

    def calculate_fuel(tug_id, route_indices, start_times):
        """Helper to calculate total fuel consumption for a candidate route."""
        if not route_indices: return 0.0
        
        hp = problem_state['tugboat_horsepower'][tug_id]
        alpha = problem_state['tugboat_alpha'][tug_id]
        beta = problem_state['tugboat_beta'][tug_id]
        base_id = tug_base_map[tug_id]
        
        total_fuel = 0.0
        curr_node = base_id
        
        for task_id in route_indices:
            # Transit to task
            dist_key = f"{curr_node}_{task_id}"
            transit_time = time_matrix.get(dist_key, 0.0)
            total_fuel += transit_time * beta * hp
            
            # Service fuel
            service_duration = problem_state['task_service_time'][task_id-1]
            total_fuel += service_duration * alpha * hp
            curr_node = task_id
            
        # Return to base
        return_node = num_tasks + abs(base_id)
        return_key = f"{curr_node}_{return_node}"
        total_fuel += time_matrix.get(return_key, 0.0) * beta * hp
        return total_fuel

    best_op = None
    
    # 2. Iterate through uncompleted tasks
    for task_id in uncompleted_tasks:
        req_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        early_s = problem_state['task_time_window_lower'][task_id-1]
        late_s = problem_state['task_time_window_upper'][task_id-1]
        dur = problem_state['task_service_time'][task_id-1]
        
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            
            # C7: Check Base Capacity if tugboat is currently unused
            if not routes[k]:
                current_base_count = base_usage.get(base_id, 0)
                # base_capacity indices are 0 to p-1, map base_id -1 to index 0
                if current_base_count >= problem_state['base_capacity'][abs(base_id)-1]:
                    continue
            
            # Determine current state of tugboat
            if not routes[k]:
                curr_node = base_id
                curr_time = 0.0
            else:
                last_task = routes[k][-1]
                curr_node = last_task
                curr_time = task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
            
            # Time Feasibility
            travel_key = f"{curr_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arr_time = curr_time + time_matrix[travel_key]
            if arr_time > late_s: continue
            
            # Return Trip Feasibility (C11)
            return_node = num_tasks + abs(base_id)
            return_time = time_matrix.get(f"{task_id}_{return_node}", 0.0)
            if max(arr_time, early_s) + dur + return_time > planning_horizon:
                continue
                
            # Fuel Feasibility (C14)
            potential_route = routes[k] + [task_id]
            # We don't know the final start_time yet (depends on collaborators), 
            # but fuel in this model depends on duration/travel, not start time.
            if calculate_fuel(k, potential_route, None) > problem_state['tugboat_fuel_capacity'][k]:
                continue
                
            candidates.append({
                'id': k,
                'arrival': arr_time,
                'hp': problem_state['tugboat_horsepower'][k]
            })
            
        if not candidates: continue
        
        # Sort candidates by arrival time to minimize waiting
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            
            actual_start = max(max_arrival, early_s)
            
            if current_hp >= req_hp:
                if actual_start <= late_s:
                    # Double check time feasibility for all selected (return trip)
                    feasible_all = True
                    for tid in selected_tugs:
                        ret_time = time_matrix.get(f"{task_id}_{num_tasks + abs(tug_base_map[tid])}", 0.0)
                        if actual_start + dur + ret_time > planning_horizon:
                            feasible_all = False
                            break
                    
                    if feasible_all:
                        best_op = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=actual_start
                        )
                        return best_op, algorithm_data
                break # Move to next task if this group failed
            
            if len(selected_tugs) >= max_tugs:
                break

    return None, algorithm_data
import math
from typing import List, Dict, Union, Tuple

def spatio_temporal_savings_v2_f8k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Spatio-Temporal Savings heuristic with strict feasibility checks for:
    1. Multi-tugboat collaborative horsepower requirements.
    2. Fuel capacity (including return trip).
    3. Base capacity (dispatch limits).
    4. Time window propagation.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_base = problem_state['tugboat_base_assignment']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    base_cap = problem_state['base_capacity']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']

    # 2. Identify Unassigned Tasks
    # A task might be partially assigned (needs more HP) or fully unassigned
    uncompleted_tasks = []
    for i in range(1, num_tasks + 1):
        assigned_tugs = current_sol.task_tugboats.get(i, [])
        current_hp = sum(tug_hp[k] for k in assigned_tugs)
        if current_hp < task_min_hp[i-1] or len(assigned_tugs) == 0:
            uncompleted_tasks.append(i)
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Helper: Calculate Fuel Consumption for a potential move
    def check_fuel_and_time(tug_idx, task_id, target_start_time):
        route = current_sol.routes[tug_idx]
        home_base = tug_base[tug_idx]
        dest_node = num_tasks + abs(home_base)
        
        # Calculate current fuel spent
        fuel_spent = 0.0
        curr_time = 0.0
        prev_node = home_base
        
        # Reconstruct path: Base -> Task1 -> Task2 ... -> NewTask -> Base
        full_path = route + [task_id]
        
        for node in full_path:
            # Travel to node
            travel_key = f"{prev_node}_{node}"
            if travel_key not in time_matrix: return False, 0
            t_travel = time_matrix[travel_key]
            fuel_spent += t_travel * tug_beta[tug_idx] * tug_hp[tug_idx]
            
            # Service at node
            dur = problem_state['task_service_time'][node-1]
            fuel_spent += dur * tug_alpha[tug_idx] * tug_hp[tug_idx]
            prev_node = node
            
        # Return to base
        return_key = f"{prev_node}_{dest_node}"
        if return_key not in time_matrix: return False, 0
        fuel_spent += time_matrix[return_key] * tug_beta[tug_idx] * tug_hp[tug_idx]
        
        if fuel_spent > tug_fuel_cap[tug_idx]:
            return False, 0
        
        # Check planning horizon
        if target_start_time + problem_state['task_service_time'][task_id-1] + time_matrix[return_key] > planning_horizon:
            return False, 0
            
        return True, fuel_spent

    # 4. Check Base Capacity
    base_usage = {}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b = tug_base[k]
            base_usage[b] = base_usage.get(b, 0) + 1

    # 5. Heuristic Selection Logic
    # Prioritize tasks that are already started but need more HP (Collaborative)
    for task_id in uncompleted_tasks:
        assigned_tugs = current_sol.task_tugboats.get(task_id, [])
        if len(assigned_tugs) > 0 and len(assigned_tugs) < task_max_tugs[task_id-1]:
            # Try to find an additional tugboat for this task
            start_time = current_sol.task_start_times[task_id]
            for k in range(num_tugboats):
                if k in assigned_tugs: continue
                
                # Must be at the end of its current route or empty
                route = current_sol.routes[k]
                prev_node = route[-1] if route else tug_base[k]
                
                # Check Base Capacity if starting new route
                if not route:
                    if base_usage.get(tug_base[k], 0) >= base_cap[abs(tug_base[k])-1]:
                        continue

                travel_key = f"{prev_node}_{task_id}"
                if travel_key in time_matrix:
                    arrival = (current_sol.task_start_times[route[-1]] + problem_state['task_service_time'][route[-1]-1] if route else 0) + time_matrix[travel_key]
                    if arrival <= start_time: # Must arrive before the already fixed start time
                        feasible, _ = check_fuel_and_time(k, task_id, start_time)
                        if feasible:
                            return AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=start_time), algorithm_data

    # 6. Savings-based fallback for new tasks
    # Simple Greedy: Find task-tugboat pair with earliest feasible start
    best_candidate = None
    earliest_start = float('inf')

    for task_id in uncompleted_tasks:
        if len(current_sol.task_tugboats.get(task_id, [])) >= task_max_tugs[task_id-1]:
            continue
            
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            # Check if tugboat is already assigned to this task
            if task_id in current_sol.task_tugboats and k in current_sol.task_tugboats[task_id]:
                continue
                
            prev_node = route[-1] if route else tug_base[k]
            
            # Base capacity check
            if not route and base_usage.get(tug_base[k], 0) >= base_cap[abs(tug_base[k])-1]:
                continue

            travel_key = f"{prev_node}_{task_id}"
            if travel_key in time_matrix:
                ready_time = 0.0
                if route:
                    last_task = route[-1]
                    ready_time = current_sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
                
                arrival = ready_time + time_matrix[travel_key]
                start_t = max(arrival, problem_state['task_time_window_lower'][task_id-1])
                
                if start_t <= problem_state['task_time_window_upper'][task_id-1]:
                    feasible, _ = check_fuel_and_time(k, task_id, start_t)
                    if feasible:
                        if start_t < earliest_start:
                            earliest_start = start_t
                            best_candidate = (k, task_id, start_t)

    if best_candidate:
        return AppendTaskOperator(tugboat_ids=best_candidate[0], task_id=best_candidate[1], start_time=best_candidate[2]), algorithm_data

    return None, algorithm_data
import math
from typing import List, Dict, Union

def clarke_wright_robust_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Standardized Clarke-Wright Savings heuristic with robust feasibility checks.
    Fixes: Collaborative task assignment, Fuel capacity validation, Base capacity limits, 
    and Planning horizon return-to-base checks.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    base_assignments = problem_state['tugboat_base_assignment']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    base_caps = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # Track current base usage (C7/C8)
    base_usage = {} # Base index (negative) -> count
    for k, route in enumerate(current_sol.routes):
        if route:
            b_id = base_assignments[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # Helper to calculate fuel for a specific tugboat k
    def get_fuel_consumed(tug_idx, route, new_task=None, new_start_time=None):
        b_id = base_assignments[tug_idx]
        b_dest = num_tasks + abs(b_id)
        hp = tug_hp[tug_idx]
        alpha = problem_state['tugboat_alpha'][tug_idx]
        beta = problem_state['tugboat_beta'][tug_idx]
        
        total_fuel = 0.0
        curr_node = b_id
        
        # Calculate for existing route + the potential new task
        temp_route = route + ([new_task] if new_task else [])
        if not temp_route: return 0.0
        
        for i, task in enumerate(temp_route):
            # Transit to task
            transit_key = f"{curr_node}_{task}"
            if transit_key not in time_matrix: return float('inf')
            total_fuel += time_matrix[transit_key] * hp * beta
            # Service at task
            total_fuel += problem_state['task_service_time'][task-1] * hp * alpha
            curr_node = task
            
        # Transit back to base
        return_key = f"{curr_node}_{b_dest}"
        if return_key not in time_matrix: return float('inf')
        total_fuel += time_matrix[return_key] * hp * beta
        return total_fuel

    # 2. Identify candidate tasks (prioritizing uncompleted)
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # 3. Clarke-Wright Logic: Find best task-tugboat(s) match
    # We iterate through uncompleted tasks and try to find a feasible set of tugboats
    for task_id in uncompleted:
        req_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        # Find all available/eligible tugboats for this task
        potential_tugs = []
        for k in range(num_tugboats):
            b_id = base_assignments[k]
            b_dest = num_tasks + abs(b_id)
            route = current_sol.routes[k]
            
            # Check Base Capacity if tugboat is currently idle
            if not route and base_usage.get(b_id, 0) >= base_caps[abs(b_id)-1]:
                continue
            
            # Determine earliest arrival
            if not route:
                last_node = b_id
                ready_time = 0
            else:
                last_node = route[-1]
                ready_time = current_sol.task_start_times[last_node] + problem_state['task_service_time'][last_node-1]
            
            travel_key = f"{last_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_time = ready_time + time_matrix[travel_key]
            start_time = max(problem_state['task_time_window_lower'][task_id-1], arrival_time)
            
            # Time Window (C10) and Planning Horizon (C11)
            if start_time > problem_state['task_time_window_upper'][task_id-1]: continue
            
            # Return to base check (C11)
            finish_time = start_time + problem_state['task_service_time'][task_id-1]
            ret_key = f"{task_id}_{b_dest}"
            if ret_key not in time_matrix: continue
            if finish_time + time_matrix[ret_key] > planning_horizon: continue
            
            # Fuel check (C14)
            if get_fuel_consumed(k, route, task_id, start_time) > fuel_caps[k]: continue
            
            potential_tugs.append((k, start_time))
            
        # Sort potential tugboats by efficiency (e.g., those that arrive earliest)
        potential_tugs.sort(key=lambda x: x[1])
        
        # Try to satisfy horsepower requirement (C2) using up to max_tugs (C1)
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for k, s_time in potential_tugs:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_start = max(latest_start, s_time)
            
            if current_hp >= req_hp:
                # We found a valid group. Now verify all can start at 'latest_start'
                # (re-check fuel/time with the synchronized start time)
                feasible_group = True
                for tk in selected_tugs:
                    # Re-verify fuel with the potentially delayed start time
                    # In this model, fuel is distance-based, so start_time delay doesn't change fuel
                    # but we must check if latest_start still fits window
                    if latest_start > problem_state['task_time_window_upper'][task_id-1]:
                        feasible_group = False; break
                
                if feasible_group and len(selected_tugs) <= max_tugs:
                    return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_start), algorithm_data
                else:
                    # If adding more tugs doesn't help or violates max_tugs, stop this group
                    if len(selected_tugs) >= max_tugs: break

    return None, algorithm_data
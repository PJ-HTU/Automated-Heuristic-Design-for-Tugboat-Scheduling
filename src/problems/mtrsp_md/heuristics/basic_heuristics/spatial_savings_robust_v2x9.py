import math
from typing import List, Dict, Union, Tuple

def spatial_savings_robust_v2x9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-and-Wright Savings heuristic for MTRSP-MB.
    Fixes feasibility by:
    1. Validating round-trip fuel and time (return to base).
    2. Checking base departure capacity (delta_b).
    3. Handling collaborative tasks (multi-tugboat assignments).
    4. Strict adherence to the node encoding rules.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    planning_horizon = problem_state['planning_horizon']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Helper: Calculate total fuel consumed by a route
    def check_route_feasibility(k_id, task_id, start_time, is_append=True):
        hp = problem_state['tugboat_horsepower'][k_id]
        alpha = problem_state['tugboat_alpha'][k_id]
        beta = problem_state['tugboat_beta'][k_id]
        fuel_cap = problem_state['tugboat_fuel_capacity'][k_id]
        base_node = current_sol.tugboat_base_assignment[k_id]
        dest_node = num_tasks + abs(base_node)
        
        # Calculate current fuel and time used
        route = current_sol.routes[k_id]
        curr_fuel = 0.0
        curr_time = 0.0
        prev_node = base_node
        
        # Re-trace existing route for fuel
        for t in route:
            # Travel to task
            d_travel = time_matrix.get(f"{prev_node}_{t}", 999.0)
            curr_fuel += d_travel * beta * hp
            # Service
            curr_fuel += problem_state['task_service_time'][t-1] * alpha * hp
            prev_node = t
        
        # Evaluate adding new task
        d_to_new = time_matrix.get(f"{prev_node}_{task_id}", 999.0)
        fuel_to_new = d_to_new * beta * hp
        fuel_service_new = problem_state['task_service_time'][task_id-1] * alpha * hp
        
        # Return to base from new task
        d_return = time_matrix.get(f"{task_id}_{dest_node}", 999.0)
        fuel_return = d_return * beta * hp
        
        total_fuel = curr_fuel + fuel_to_new + fuel_service_new + fuel_return
        finish_time = start_time + problem_state['task_service_time'][task_id-1]
        arrival_at_base = finish_time + d_return
        
        # Constraints: Fuel, Planning Horizon, and Task Window
        if total_fuel > fuel_cap: return False
        if arrival_at_base > planning_horizon: return False
        if start_time < problem_state['task_time_window_lower'][task_id-1]: return False
        if start_time > problem_state['task_time_window_upper'][task_id-1]: return False
        
        return True

    # Check Base Capacity (C7)
    base_usage = {}
    for k_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b = current_sol.tugboat_base_assignment[k_id]
            base_usage[b] = base_usage.get(b, 0) + 1

    # 2. Strategy: Try to fulfill tasks starting with the most restrictive time windows
    uncompleted_tasks.sort(key=lambda x: problem_state['task_time_window_lower'][x-1])

    for t_id in uncompleted_tasks:
        min_hp_req = problem_state['task_min_horsepower'][t_id-1]
        max_tugs = problem_state['task_max_tugs'][t_id-1]
        
        # Find candidates (tugboats that can reach this task in time)
        candidates = []
        for k_id in range(num_tugboats):
            base_node = current_sol.tugboat_base_assignment[k_id]
            route = current_sol.routes[k_id]
            
            # Determine earliest possible arrival
            if not route:
                # Check base capacity before starting new route
                if base_usage.get(base_node, 0) >= problem_state['base_capacity'][abs(base_node)-1]:
                    continue
                prev_node = base_node
                ready_time = 0.0
            else:
                prev_node = route[-1]
                ready_time = current_sol.task_start_times[prev_node] + problem_state['task_service_time'][prev_node-1]
            
            travel_time = time_matrix.get(f"{prev_node}_{t_id}", 999.0)
            arrival_time = ready_time + travel_time
            start_time = max(arrival_time, problem_state['task_time_window_lower'][t_id-1])
            
            if check_route_feasibility(k_id, t_id, start_time):
                # Score candidate: prefer those already in motion (savings) or those with high HP
                score = 1000 - travel_time + (0.1 * problem_state['tugboat_horsepower'][k_id])
                candidates.append((k_id, start_time, score))
        
        # Sort candidates by score
        candidates.sort(key=lambda x: x[2], reverse=True)
        
        # Try to satisfy HP requirement
        selected_tugs = []
        current_hp = 0.0
        earliest_start = 0.0
        
        for k_id, s_time, _ in candidates:
            selected_tugs.append(k_id)
            current_hp += problem_state['tugboat_horsepower'][k_id]
            earliest_start = max(earliest_start, s_time)
            
            if current_hp >= min_hp_req:
                # Final check on start time for all selected tugs
                all_feasible = True
                for k_check in selected_tugs:
                    if not check_route_feasibility(k_check, t_id, earliest_start):
                        all_feasible = False
                        break
                
                if all_feasible and len(selected_tugs) <= max_tugs:
                    return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=t_id, start_time=earliest_start), algorithm_data
                else:
                    # If adding this tug broke feasibility or exceeded count, we can't easily use this set
                    # Reset and try next combination or next task
                    break 

    return None, algorithm_data
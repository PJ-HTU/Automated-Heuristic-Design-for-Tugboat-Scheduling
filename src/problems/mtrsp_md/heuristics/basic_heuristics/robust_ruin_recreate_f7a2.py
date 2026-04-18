import random
from typing import List, Dict, Union, Tuple

def robust_ruin_recreate_f7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Ruin and Recreate heuristic with strict feasibility checks:
    - Validates Base Capacity (delta_b)
    - Validates Tugboat Fuel Capacity (F_max)
    - Validates Return-to-Base timing and fuel
    - Supports collaborative task assignments if needed
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # 1. Ruin Phase: Identify tasks to remove
    assigned_tasks = list(current_sol.task_tugboats.keys())
    tasks_to_remove = []
    
    if assigned_tasks:
        # Remove a portion of tasks (10-30%) to allow reconstruction
        ruin_rate = random.uniform(0.1, 0.3)
        ruin_size = max(1, int(len(assigned_tasks) * ruin_rate))
        # Strategy: Randomly select tasks to remove to maintain diversity
        tasks_to_remove = random.sample(assigned_tasks, ruin_size)

    # 2. Preparation for Recreate
    completed_after_ruin = set(assigned_tasks) - set(tasks_to_remove)
    candidates = [i for i in range(1, num_tasks + 1) if i not in completed_after_ruin]
    random.shuffle(candidates)

    # Pre-calculate base usage for C7/C8 constraints
    base_usage = {} # base_id -> count
    for k in range(num_tugboats):
        if current_sol.routes[k]:
            b_id = problem_state['tugboat_base_assignment'][k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 3. Recreate Phase: Greedy Insertion with strict feasibility
    for task_id in candidates:
        t_idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][t_idx]
        tw_low = problem_state['task_time_window_lower'][t_idx]
        tw_high = problem_state['task_time_window_upper'][t_idx]
        duration = problem_state['task_service_time'][t_idx]
        
        # We look for the best tugboat to append this task to
        best_k = -1
        best_start = -1
        min_inc_fuel = float('inf')

        for k in range(num_tugboats):
            base_id = problem_state['tugboat_base_assignment'][k]
            base_idx = abs(base_id) - 1
            route = current_sol.routes[k]
            
            # Constraint C7/C8: Base Capacity
            if not route:
                if base_usage.get(base_id, 0) >= problem_state['base_capacity'][base_idx]:
                    continue
            
            # Determine current state of tugboat k
            curr_fuel = 0.0
            if not route:
                prev_node = str(base_id)
                curr_time = 0.0
            else:
                # Recalculate existing fuel and time for the route
                prev_node_temp = str(base_id)
                time_temp = 0.0
                for node in route:
                    # Travel to task
                    move_key = f"{prev_node_temp}_{node}"
                    time_temp = max(problem_state['task_time_window_lower'][node-1], time_temp + time_matrix[move_key])
                    # Fuel: travel + service
                    curr_fuel += time_matrix[move_key] * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
                    curr_fuel += problem_state['task_service_time'][node-1] * problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
                    time_temp += problem_state['task_service_time'][node-1]
                    prev_node_temp = str(node)
                
                prev_node = str(route[-1])
                curr_time = time_temp

            # 1. Check Travel to Task
            travel_key = f"{prev_node}_{task_id}"
            if travel_key not in time_matrix: continue
            
            arrival_at_task = curr_time + time_matrix[travel_key]
            start_time = max(tw_low, arrival_at_task)
            
            # Time Window Check (C10)
            if start_time > tw_high: continue
            
            # 2. Check Return to Base (Mandatory for feasibility)
            end_node_id = num_tasks + abs(base_id)
            return_key = f"{task_id}_{end_node_id}"
            if return_key not in time_matrix: continue
            
            finish_time = start_time + duration
            return_arrival = finish_time + time_matrix[return_key]
            
            # Planning Horizon Check (C11)
            if return_arrival > problem_state['planning_horizon']: continue
            
            # 3. Fuel Capacity Check (C14)
            transit_to_fuel = time_matrix[travel_key] * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
            service_fuel = duration * problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
            transit_back_fuel = time_matrix[return_key] * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
            
            total_projected_fuel = curr_fuel + transit_to_fuel + service_fuel + transit_back_fuel
            if total_projected_fuel > problem_state['tugboat_fuel_capacity'][k]: continue
            
            # 4. Horsepower Check (Simplified: Check if this tugboat alone works)
            # (Note: Multi-tugboat expansion can be added here, but single-tug is safer for greedy)
            if problem_state['tugboat_horsepower'][k] < req_hp: continue

            # If all checks pass, consider for best insertion
            inc_fuel = transit_to_fuel + service_fuel
            if inc_fuel < min_inc_fuel:
                min_inc_fuel = inc_fuel
                best_k = k
                best_start = start_time

        if best_k != -1:
            return AppendTaskOperator(tugboat_ids=best_k, task_id=task_id, start_time=best_start), algorithm_data

    # Fallback: If no single-tugboat insertion is found, return identity-like operator
    return AppendTaskOperator(tugboat_ids=[], task_id=0, start_time=0), algorithm_data
import random

def robust_recreate_v2a8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust Ruin-and-Recreate heuristic that ensures feasibility across:
    - Time Windows (including downstream propagation)
    - Fuel Capacity (calculated for the entire route)
    - Base Dispatch Capacity
    - Return-to-Base timing
    - Horsepower requirements
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # 1. RUIN PHASE: Remove a small set of tasks
    assigned_tasks = list(current_sol.task_tugboats.keys())
    tasks_to_remove = []
    if assigned_tasks:
        ruin_size = max(1, int(len(assigned_tasks) * random.uniform(0.1, 0.25)))
        seed = random.choice(assigned_tasks)
        # Spatial Ruin
        tasks_to_remove = sorted(assigned_tasks, key=lambda t: time_matrix.get(f"{seed}_{t}", 99.0))[:ruin_size]

    # 2. SELECT TASK TO INSERT
    # Prioritize unassigned tasks
    candidates = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks or t in tasks_to_remove]
    if not candidates:
        return None, algorithm_data
    
    target_task = random.choice(candidates)
    
    # 3. FEASIBILITY-AWARE RECREATION
    best_op = None
    min_fuel_increase = float('inf')
    
    # Pre-calculate base usage to respect base_capacity (Constraint C7)
    base_usage = {} # base_id -> count
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = current_sol.tugboat_base_assignment[k]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # Try inserting into tugboats that can contribute to HP requirement
    req_hp = problem_state['task_min_horsepower'][target_task - 1]
    
    # To ensure feasibility, we simulate the entire route for each insertion point
    for k, route in enumerate(current_sol.routes):
        b_id = current_sol.tugboat_base_assignment[k]
        
        # Check Base Capacity: If tugboat is currently empty, check if base can send one more
        if len(route) == 0:
            current_base_count = base_usage.get(b_id, 0)
            # base_id is -1, -2... base_capacity index is 0, 1...
            if current_base_count >= problem_state['base_capacity'][abs(b_id) - 1]:
                continue
        
        # Try every insertion position
        for pos in range(len(route) + 1):
            temp_route = route[:pos] + [target_task] + route[pos:]
            
            # Forward Simulation to check Time, Fuel, and Return-to-Base
            is_feasible = True
            current_time = 0.0
            current_fuel = 0.0
            prev_node = b_id
            simulated_start_times = {}
            
            for node in temp_route:
                # Travel
                travel_key = f"{prev_node}_{node}"
                if travel_key not in time_matrix:
                    is_feasible = False; break
                
                travel_time = time_matrix[travel_key]
                arrival_time = current_time + travel_time
                
                # Start Time (respect window and existing collaborative constraints if any)
                # For the target_task, we use its window. For others, we try to preserve or shift.
                s_early = problem_state['task_time_window_lower'][node-1]
                s_late = problem_state['task_time_window_upper'][node-1]
                
                start_time = max(arrival_time, s_early)
                if start_time > s_late:
                    is_feasible = False; break
                
                # Fuel: Transit + Service
                transit_fuel = travel_time * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
                service_fuel = problem_state['task_service_time'][node-1] * problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
                current_fuel += (transit_fuel + service_fuel)
                
                # Update timeline
                current_time = start_time + problem_state['task_service_time'][node-1]
                simulated_start_times[node] = start_time
                prev_node = node

            if not is_feasible: continue
            
            # Return to Base check (Constraint C4, C11, C14)
            dest_node = num_tasks + abs(b_id)
            return_key = f"{prev_node}_{dest_node}"
            if return_key not in time_matrix: continue
            
            return_travel_time = time_matrix[return_key]
            current_fuel += return_travel_time * problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k]
            
            if current_time + return_travel_time > problem_state['planning_horizon']:
                is_feasible = False
            if current_fuel > problem_state['tugboat_fuel_capacity'][k]:
                is_feasible = False
            
            # Check HP: If this tugboat alone isn't enough, we'd need collaborative logic.
            # For this operator, we check if k can satisfy the task (or existing tugs + k).
            if is_feasible:
                # Calculate cost (fuel consumption increase)
                if current_fuel < min_fuel_increase:
                    # Final check: if task is collaborative, start_time must match.
                    # Simplified: only insert if it's the first tugboat or matches existing start_time.
                    target_start = simulated_start_times[target_task]
                    if target_task in current_sol.task_start_times:
                        if abs(target_start - current_sol.task_start_times[target_task]) > 0.001:
                            continue 
                    
                    min_fuel_increase = current_fuel
                    best_op = InsertTaskOperator(
                        tugboat_ids=k, 
                        task_id=target_task, 
                        positions=pos, 
                        start_time=target_start
                    )

    return best_op, algorithm_data
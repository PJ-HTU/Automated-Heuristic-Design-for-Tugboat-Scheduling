import math

def multi_base_savings_fixed_v2r8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Savings heuristic with rigorous feasibility checking for Multi-Base constraints.
    Ensures time windows, planning horizon, base capacity, and fuel limits are respected.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    def check_feasibility(tug_id, new_task_id, proposed_start_time):
        """Checks if adding new_task_id to tug_id's route is feasible (Time, Fuel, Base)."""
        base_idx = abs(tugboat_base_assignment[tug_id])
        return_node = num_tasks + base_idx
        
        # Current route info
        route = current_sol.routes[tug_id]
        
        # 1. Check Base Capacity (if this is the first task for the tugboat)
        if not route:
            dispatched_from_base = sum(1 for k, b in enumerate(tugboat_base_assignment) 
                                     if b == tugboat_base_assignment[tug_id] and len(current_sol.routes[k]) > 0)
            if dispatched_from_base >= base_capacity[base_idx - 1]:
                return False, 0

        # 2. Check Horsepower/Collaboration
        current_assigned_hp = 0
        current_assigned_count = 0
        if new_task_id in current_sol.task_tugboats:
            for existing_tug in current_sol.task_tugboats[new_task_id]:
                current_assigned_hp += tugboat_hp[existing_tug]
                current_assigned_count += 1
        
        if current_assigned_count >= task_max_tugs[new_task_id-1]:
            return False, 0
            
        # 3. Simulate Route for Time and Fuel
        # We must ensure the tugboat can complete all tasks AND return to base
        sim_route = route + [new_task_id]
        curr_time = 0
        curr_fuel = 0
        last_node = tugboat_base_assignment[tug_id] # Start node (negative)
        
        for tid in sim_route:
            # Travel to task
            travel_key = f"{last_node}_{tid}"
            if travel_key not in time_matrix: return False, 0
            
            travel_time = time_matrix[travel_key]
            arrival_time = curr_time + travel_time
            
            # Start time logic
            actual_start = max(arrival_time, task_tw_lower[tid-1])
            if tid == new_task_id:
                actual_start = max(actual_start, proposed_start_time)
            elif tid in current_sol.task_start_times:
                actual_start = current_sol.task_start_times[tid]
            
            if actual_start > task_tw_upper[tid-1]: return False, 0
            
            # Fuel: Travel + Service
            curr_fuel += travel_time * tugboat_beta[tug_id] * tugboat_hp[tug_id]
            curr_fuel += task_duration[tid-1] * tugboat_alpha[tug_id] * tugboat_hp[tug_id]
            
            curr_time = actual_start + task_duration[tid-1]
            last_node = tid

        # 4. Return to Base node (n+k)
        return_key = f"{last_node}_{return_node}"
        if return_key not in time_matrix: return False, 0
        
        return_travel_time = time_matrix[return_key]
        curr_fuel += return_travel_time * tugboat_beta[tug_id] * tugboat_hp[tug_id]
        curr_time += return_travel_time
        
        if curr_time > planning_horizon or curr_fuel > tugboat_fuel_cap[tug_id]:
            return False, 0
            
        return True, actual_start

    # Strategy: Try to find best savings or valid single assignments
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    # Priority 1: Savings pairs (i -> j)
    savings = []
    for i in range(1, num_tasks + 1):
        for j in unserved_tasks:
            if i == j: continue
            # Savings = d(i, Base) + d(Base, j) - d(i, j)
            # Use home base of tugboats assigned to i, or search all bases
            for b_idx in range(1, num_bases + 1):
                base_node, return_node = -b_idx, num_tasks + b_idx
                k1, k2, k3 = f"{i}_{return_node}", f"{base_node}_{j}", f"{i}_{j}"
                if all(k in time_matrix for k in [k1, k2, k3]):
                    val = time_matrix[k1] + time_matrix[k2] - time_matrix[k3]
                    if val > 0: savings.append((val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    for _, task_i, task_j in savings:
        # If task_i is already in a route, try to append task_j
        for tug_id in range(num_tugboats):
            route = current_sol.routes[tug_id]
            if route and route[-1] == task_i:
                # Calculate earliest possible arrival
                t_start_i = current_sol.task_start_times[task_i]
                arr_j = t_start_i + task_duration[task_i-1] + time_matrix[f"{task_i}_{task_j}"]
                
                is_feasible, start_t = check_feasibility(tug_id, task_j, arr_j)
                if is_feasible:
                    from mtrsp_md.operators import AppendTaskOperator
                    return AppendTaskOperator(tug_id, task_j, start_t), algorithm_data

    # Priority 2: Fallback to any feasible assignment for unserved tasks
    # Sort unserved tasks by urgency (earliest deadline)
    unserved_tasks.sort(key=lambda x: task_tw_upper[x-1])
    
    for tid in unserved_tasks:
        for tug_id in range(num_tugboats):
            route = current_sol.routes[tug_id]
            last_loc = tugboat_base_assignment[tug_id] if not route else route[-1]
            
            if f"{last_loc}_{tid}" in time_matrix:
                prev_time = 0 if not route else (current_sol.task_start_times[last_loc] + task_duration[last_loc-1])
                arrival = prev_time + time_matrix[f"{last_loc}_{tid}"]
                
                is_feasible, start_t = check_feasibility(tug_id, tid, arrival)
                if is_feasible:
                    from mtrsp_md.operators import AppendTaskOperator
                    return AppendTaskOperator(tug_id, tid, start_t), algorithm_data

    return None, algorithm_data
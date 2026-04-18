import math

def clarke_wright_feasible_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-Wright Savings heuristic with strict feasibility checks for 
    Multi-Base constraints, fuel capacity, base capacity, and time windows.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    task_min_hp = problem_state['task_min_horsepower']
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    
    current_solution = problem_state['current_solution']
    
    # Identify Unscheduled Tasks
    scheduled_tasks = set(current_solution.task_tugboats.keys())
    unscheduled_tasks = [i for i in range(1, num_tasks + 1) if i not in scheduled_tasks]
    
    if not unscheduled_tasks:
        return None, algorithm_data

    # Helper to calculate fuel for a specific tugboat and route
    def calculate_route_fuel(k, route_nodes):
        if not route_nodes: return 0.0
        base_id = tugboat_base_assignment[k]
        total_fuel = 0.0
        curr_node = base_id
        
        # Transit to first, between tasks, and return to base
        # route_nodes only contains task IDs
        for i, next_node in enumerate(route_nodes):
            # Travel to next task
            t_travel = time_matrix.get(f"{curr_node}_{next_node}", 1e6)
            total_fuel += t_travel * tugboat_beta[k] * tugboat_hp[k]
            # Service at task
            total_fuel += task_service_time[next_node-1] * tugboat_alpha[k] * tugboat_hp[k]
            curr_node = next_node
            
        # Return to base
        dest_node = num_tasks + abs(base_id)
        t_return = time_matrix.get(f"{curr_node}_{dest_node}", 1e6)
        total_fuel += t_return * tugboat_beta[k] * tugboat_hp[k]
        return total_fuel

    # Calculate current base usage
    base_usage = {b: 0 for b in range(-num_bases, 0)}
    for k, route in enumerate(current_solution.routes):
        if len(route) > 0:
            base_usage[tugboat_base_assignment[k]] += 1

    # 2. Savings Calculation (S_ij = d_bi + d_jd - d_ij)
    savings = []
    for i in unscheduled_tasks:
        for j in unscheduled_tasks:
            if i == j: continue
            edge_ij = time_matrix.get(f"{i}_{j}", 1e6)
            # Find best saving across all bases
            best_s = -1e6
            for b in range(1, num_bases + 1):
                d_bi = time_matrix.get(f"-{b}_{i}", 1e6)
                d_jb = time_matrix.get(f"{j}_{num_tasks + b}", 1e6)
                best_s = max(best_s, d_bi + d_jb - edge_ij)
            if best_s > 0:
                savings.append(((i, j), best_s))
    
    savings.sort(key=lambda x: x[1], reverse=True)

    # 3. Attempt to implement savings
    for (i, j), val in savings:
        for k in range(num_tugboats):
            # Constraint: Tugboat must be empty to start a new C-W sequence
            if len(current_solution.routes[k]) > 0: continue
            
            base_id = tugboat_base_assignment[k]
            # Constraint: Base Capacity (C7)
            if base_usage[base_id] >= base_capacity[abs(base_id)-1]: continue
            
            # Constraint: Horsepower (C2)
            if tugboat_hp[k] < task_min_hp[i-1] or tugboat_hp[k] < task_min_hp[j-1]: continue
            
            # Time Propagation
            t_bi = time_matrix.get(f"{base_id}_{i}", 1e6)
            arr_i = max(t_bi, task_tw_lower[i-1])
            if arr_i > task_tw_upper[i-1]: continue
            
            t_ij = time_matrix.get(f"{i}_{j}", 1e6)
            arr_j = max(arr_i + task_service_time[i-1] + t_ij, task_tw_lower[j-1])
            if arr_j > task_tw_upper[j-1]: continue
            
            # Return to base time (C11)
            dest_node = num_tasks + abs(base_id)
            t_return = time_matrix.get(f"{j}_{dest_node}", 1e6)
            if arr_j + task_service_time[j-1] + t_return > planning_horizon: continue
            
            # Fuel Capacity (C14)
            if calculate_route_fuel(k, [i, j]) > tugboat_fuel_cap[k]: continue
            
            # If all pass, append first task (i)
            from typing import Union
            return AppendTaskOperator(tugboat_ids=k, task_id=i, start_time=arr_i), algorithm_data

    # 4. Fallback: Simple Single Task Assignment
    for i in unscheduled_tasks:
        for k in range(num_tugboats):
            base_id = tugboat_base_assignment[k]
            
            # Strict Feasibility Checks for Single Task
            if len(current_solution.routes[k]) == 0:
                if base_usage[base_id] >= base_capacity[abs(base_id)-1]: continue
            
            # Get current end node and time
            if len(current_solution.routes[k]) == 0:
                curr_node = base_id
                curr_time = 0.0
            else:
                last_task = current_solution.routes[k][-1]
                curr_node = last_task
                curr_time = current_solution.task_start_times[last_task] + task_service_time[last_task-1]
            
            t_move = time_matrix.get(f"{curr_node}_{i}", 1e6)
            arr_i = max(curr_time + t_move, task_tw_lower[i-1])
            
            # Basic Feasibility
            if arr_i > task_tw_upper[i-1]: continue
            if tugboat_hp[k] < task_min_hp[i-1]: continue
            
            # Check Return to Base and Fuel
            temp_route = current_solution.routes[k] + [i]
            if arr_i + task_service_time[i-1] + time_matrix.get(f"{i}_{num_tasks+abs(base_id)}", 1e6) > planning_horizon: continue
            if calculate_route_fuel(k, temp_route) > tugboat_fuel_cap[k]: continue
            
            return AppendTaskOperator(tugboat_ids=k, task_id=i, start_time=arr_i), algorithm_data

    return None, algorithm_data
import math

def robust_multi_base_savings_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Savings-based heuristic with strict feasibility checks for MTRSP-MB.
    Ensures Fuel, Base Capacity, Time Window, and HP constraints are respected.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    tugboat_alpha = problem_state['tugboat_alpha']
    tugboat_beta = problem_state['tugboat_beta']
    
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    base_capacity = problem_state['base_capacity']
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']

    # 2. Pre-calculate Base Usage (C7/C8)
    base_usage = {} # base_id -> count
    for k_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = tugboat_base_assignment[k_id]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    def calculate_fuel_and_time(k_id, route_tasks):
        """Helper to validate if a route is feasible for a specific tugboat."""
        b_id = tugboat_base_assignment[k_id]
        dest_node = num_tasks + abs(b_id)
        
        curr_time = 0.0
        total_fuel = 0.0
        curr_node = b_id
        
        for t_id in route_tasks:
            # Travel to task
            travel_key = f"{curr_node}_{t_id}"
            if travel_key not in time_matrix: return None, None
            travel_t = time_matrix[travel_key]
            
            arr_time = curr_time + travel_t
            start_time = max(arr_time, task_tw_lower[t_id-1])
            
            # Check Time Window (C10)
            if start_time > task_tw_upper[t_id-1]: return None, None
            
            # Fuel: Travel (C14)
            total_fuel += travel_t * tugboat_beta[k_id] * tugboat_hp[k_id]
            # Fuel: Service (C14)
            total_fuel += task_duration[t_id-1] * tugboat_alpha[k_id] * tugboat_hp[k_id]
            
            curr_time = start_time + task_duration[t_id-1]
            curr_node = t_id

        # Return to base
        return_key = f"{curr_node}_{dest_node}"
        if return_key not in time_matrix: return None, None
        return_t = time_matrix[return_key]
        
        total_fuel += return_t * tugboat_beta[k_id] * tugboat_hp[k_id]
        end_time = curr_time + return_t
        
        # Check Fuel Capacity (C14) and Planning Horizon (C11)
        if total_fuel > tugboat_fuel_cap[k_id] or end_time > planning_horizon:
            return None, None
            
        return total_fuel, curr_time - task_duration[route_tasks[-1]-1] # Return fuel and last task start time

    # 3. Generate Savings for Candidates
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    # Also consider tasks that need more HP
    underpowered_tasks = []
    for t_id in assigned_tasks:
        current_hp = sum(tugboat_hp[k] for k in current_sol.task_tugboats[t_id])
        if current_hp < task_min_hp[t_id-1] and len(current_sol.task_tugboats[t_id]) < task_max_tugs[t_id-1]:
            underpowered_tasks.append(t_id)

    candidates = unassigned_tasks + underpowered_tasks
    if not candidates:
        return None, algorithm_data

    # 4. Try to assign/augment tasks
    for task_id in candidates:
        for k_id in range(num_tugboats):
            b_id = tugboat_base_assignment[k_id]
            
            # Check Base Capacity (C7) if tugboat is currently idle
            is_new_route = len(current_sol.routes[k_id]) == 0
            if is_new_route:
                if base_usage.get(b_id, 0) >= base_capacity[abs(b_id)-1]:
                    continue
            
            # Collaborative constraints (C1)
            current_tugs = current_sol.task_tugboats.get(task_id, [])
            if k_id in current_tugs: continue
            if len(current_tugs) >= task_max_tugs[task_id-1]: continue
            
            # Build hypothetical route
            new_route = current_sol.routes[k_id] + [task_id]
            
            # Check feasibility
            fuel, start_t = calculate_fuel_and_time(k_id, new_route)
            
            if fuel is not None:
                # If task is already in solution, we must synchronize start times
                if task_id in current_sol.task_start_times:
                    # Very strict: only allow if the tugboat can arrive exactly or before the existing start time
                    if start_t > current_sol.task_start_times[task_id] + 1e-5:
                        continue
                    start_t = current_sol.task_start_times[task_id]

                return AppendTaskOperator(k_id, task_id, start_t), algorithm_data

    return None, algorithm_data
import math

def clarke_wright_savings_mb_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Clarke-Wright Savings algorithm for MTRSP-MB.
    Fixes feasibility issues regarding:
    1. Base return time (planning horizon)
    2. Base capacity (delta_b)
    3. Fuel capacity (F_k_max)
    4. Task collaboration synchronization
    """
    # 1. Data Extraction
    num_tasks = problem_state['num_tasks']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    
    planning_horizon = problem_state['planning_horizon']
    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Pre-calculate Base Usage
    # Base IDs are -1, -2, ... -num_bases. Map to 0-indexed for capacity check.
    base_usage = [0] * num_bases
    for t_id, route in enumerate(current_sol.routes):
        if route:
            b_idx = abs(tug_base_map[t_id]) - 1
            base_usage[b_idx] += 1

    # 3. Helper: Feasibility Checker for a Tugboat
    def check_tug_feasibility(tug_id, task_id, proposed_start_time):
        b_id = tug_base_map[tug_id]
        # 1. Time Window
        if proposed_start_time > task_tw_upper[task_id-1]:
            return False
        
        # 2. Planning Horizon (Return to Base)
        # Node for return is num_tasks + abs(b_id)
        return_node = num_tasks + abs(b_id)
        travel_back = time_matrix.get(f"{task_id}_{return_node}", 0)
        if proposed_start_time + task_service_time[task_id-1] + travel_back > planning_horizon:
            return False
            
        # 3. Fuel Capacity
        # Transit Out + Service + Transit Back
        dist_out = time_matrix.get(f"{b_id}_{task_id}", 0)
        fuel_out = dist_out * tug_beta[tug_id] * tug_hp[tug_id]
        fuel_service = task_service_time[task_id-1] * tug_alpha[tug_id] * tug_hp[tug_id]
        fuel_back = travel_back * tug_beta[tug_id] * tug_hp[tug_id]
        
        if (fuel_out + fuel_service + fuel_back) > tug_fuel_cap[tug_id]:
            return False
            
        return True

    # 4. Savings Logic (Simplified for Multi-Base)
    # We prioritize tasks that are far from bases but close to each other
    savings = []
    for i in uncompleted_tasks:
        for j in uncompleted_tasks:
            if i == j: continue
            edge = f"{i}_{j}"
            if edge not in time_matrix: continue
            
            # Estimate savings based on average base distance
            avg_base_dist_i = sum(time_matrix.get(f"{i}_{num_tasks + abs(b)}", 0) for b in range(-1, -num_bases-1, -1)) / num_bases
            avg_base_dist_j = sum(time_matrix.get(f"{abs(b)}_{j}", 0) for b in range(-1, -num_bases-1, -1)) / num_bases
            
            s_val = avg_base_dist_i + avg_base_dist_j - time_matrix[edge]
            if s_val > 0:
                savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 5. Try to assign tasks
    # Strategy: Find a task (either from savings or hardest) and find a set of tugboats
    candidate_tasks = [s[1] for s in savings[:10]] + sorted(uncompleted_tasks, key=lambda x: task_min_hp[x-1], reverse=True)
    
    from typing import List
    from solution_classes import AppendTaskOperator # Assumed available in context

    for target_task in candidate_tasks:
        if target_task in completed_tasks: continue
        
        # Group tugboats by base to respect base capacity
        for b_idx in range(num_bases):
            b_id = -(b_idx + 1)
            
            # Capacity check: Can this base send more tugboats?
            # Note: If we are adding to a route, usage doesn't increase. 
            # But this heuristic focuses on starting new routes for simplicity/feasibility.
            if base_usage[b_idx] >= base_capacity[b_idx]:
                continue
                
            # Find available tugboats at this base
            available_tugs = [t for t, b in enumerate(tug_base_map) if b == b_id and not current_sol.routes[t]]
            if not available_tugs: continue
            
            # Sort by power to meet requirement efficiently
            available_tugs.sort(key=lambda x: tug_hp[x], reverse=True)
            
            selected_tugs = []
            accumulated_hp = 0
            
            # Determine earliest possible start time from this base
            travel_from_base = time_matrix.get(f"{b_id}_{target_task}", 0)
            earliest_start = max(task_tw_lower[target_task-1], travel_from_base)
            
            for t_id in available_tugs:
                if check_tug_feasibility(t_id, target_task, earliest_start):
                    selected_tugs.append(t_id)
                    accumulated_hp += tug_hp[t_id]
                    
                    if accumulated_hp >= task_min_hp[target_task-1] or len(selected_tugs) >= task_max_tugs[target_task-1]:
                        break
            
            # Final Feasibility Check for the Group
            if accumulated_hp >= task_min_hp[target_task-1] and len(selected_tugs) <= task_max_tugs[target_task-1]:
                # Update algorithm data if needed or just return
                from __main__ import AppendTaskOperator
                return AppendTaskOperator(tugboat_ids=selected_tugs, task_id=target_task, start_time=earliest_start), algorithm_data

    return None, algorithm_data
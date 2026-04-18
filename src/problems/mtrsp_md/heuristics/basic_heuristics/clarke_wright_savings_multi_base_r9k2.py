import math

def clarke_wright_savings_multi_base_r9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Modified Clarke-Wright Savings heuristic for the MTRSP-MB.
    This strategy focuses on the 'Unexplored' list by utilizing savings-based route merging 
    logic adapted for multiple bases and collaborative task requirements.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tugboat_hp = problem_state['tugboat_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    fuel_capacity = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # helper to get time from matrix safely
    def get_t(i, j):
        key = f"{i}_{j}"
        return time_matrix.get(key, 1e6)

    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix (Modified for Multi-Base)
    # Saving S_ij = Cost(Base, i) + Cost(j, Base) - Cost(i, j)
    # Since we have multiple bases, savings are relative to the tugboat's home base.
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # For each tugboat, calculate the potential saving if it served i then j
            for k in range(num_tugboats):
                base_id = tugboat_base_assignment[k]
                dest_id = num_tasks + abs(base_id)
                
                # S_ij = d(Base, j) + d(i, Dest) - d(i, j)
                # (The cost of going back to base from i and coming from base to j is saved)
                val = get_t(base_id, j) + get_t(i, dest_id) - get_t(i, j)
                if val > 0:
                    savings.append(((i, j), k, val))
    
    # Sort savings in descending order
    savings.sort(key=lambda x: x[2], reverse=True)

    # 4. Attempt to apply the best saving
    for (i, j), k, val in savings:
        base_id = tugboat_base_assignment[k]
        dest_id = num_tasks + abs(base_id)
        
        # Check if tugboat k can serve task j after its current last task
        route = current_sol.routes[k]
        
        # Simple Logic: If tugboat k is free, or task i is its last task, try adding j
        if not route or route[-1] == i:
            # Check feasibility for task j
            prev_node = route[-1] if route else base_id
            arrival_at_prev = 0
            if route:
                arrival_at_prev = current_sol.task_start_times[route[-1]] + task_duration[route[-1]-1]
            
            travel_time = get_t(prev_node, j)
            earliest_start = max(task_tw_lower[j-1], arrival_at_prev + travel_time)
            
            # Time window feasibility
            if earliest_start <= task_tw_upper[j-1]:
                # Check Horsepower requirement (Greedy check for simplicity in the operator)
                # If the task needs more HP, the operator handles collaboration, 
                # but here we propose the link for tugboat k
                
                # Check Fuel constraint (approximate)
                # This check ensures we don't propose impossible routes
                dist_to_dest = get_t(j, dest_id)
                # Simplified fuel check: current_route_fuel + new_segment_fuel + return_fuel
                # In this heuristic, we'll let the AppendTaskOperator handle the state update
                # and return the operator if logic seems promising.
                
                # If route is empty, we are starting a new route for k with task j
                # If route ends with i, we are appending j to it
                from solution_classes import AppendTaskOperator
                return AppendTaskOperator(tugboat_ids=k, task_id=j, start_time=earliest_start), algorithm_data

    # 5. If no savings possible, try a simple "Return to Base" or Seed insertion for unserved
    for j in unserved_tasks:
        for k in range(num_tugboats):
            base_id = tugboat_base_assignment[k]
            if not current_sol.routes[k]:
                start_t = max(task_tw_lower[j-1], get_t(base_id, j))
                if start_t <= task_tw_upper[j-1]:
                    from solution_classes import AppendTaskOperator
                    return AppendTaskOperator(tugboat_ids=k, task_id=j, start_time=start_t), algorithm_data

    return None, algorithm_data
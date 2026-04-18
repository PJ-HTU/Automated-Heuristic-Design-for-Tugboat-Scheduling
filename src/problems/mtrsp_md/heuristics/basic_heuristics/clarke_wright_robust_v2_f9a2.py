import math

def clarke_wright_robust_v2_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A Clarke-Wright Savings heuristic for MTRSP-MB with rigorous feasibility checks 
    for fuel, base capacity, and collaborative synchronization.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    base_caps = problem_state['base_capacity']
    current_sol = problem_state['current_solution']

    def calculate_fuel(tug_id, route, next_task, start_time):
        """Calculates total fuel used by tug_id if next_task is added."""
        base_id = tug_base_map[tug_id]
        origin = str(base_id)
        dest = str(num_tasks - base_id)
        total_fuel = 0.0
        
        # 1. Fuel for existing route
        curr_time = 0.0
        prev_node = origin
        for t_id in route:
            # Travel to task
            t_travel = time_matrix.get(f"{prev_node}_{t_id}", 999)
            total_fuel += t_travel * beta[tug_id] * tug_hp[tug_id]
            # Service
            total_fuel += service_times[t_id-1] * alpha[tug_id] * tug_hp[tug_id]
            prev_node = str(t_id)
        
        # 2. Fuel for the new task
        t_travel_new = time_matrix.get(f"{prev_node}_{next_task}", 999)
        total_fuel += t_travel_new * beta[tug_id] * tug_hp[tug_id]
        total_fuel += service_times[next_task-1] * alpha[tug_id] * tug_hp[tug_id]
        
        # 3. Fuel for return to base (Essential for C14)
        t_return = time_matrix.get(f"{next_task}_{dest}", 999)
        total_fuel += t_return * beta[tug_id] * tug_hp[tug_id]
        
        return total_fuel

    def get_earliest_start(tug_id, task_id):
        """Calculates earliest possible start time for a tugboat to reach a task."""
        route = current_sol.routes[tug_id]
        if not route:
            travel = time_matrix.get(f"{tug_base_map[tug_id]}_{task_id}", 999)
            return max(tw_lower[task_id-1], travel)
        else:
            prev_task = route[-1]
            prev_start = current_sol.task_start_times[prev_task]
            travel = time_matrix.get(f"{prev_task}_{task_id}", 999)
            arrival = prev_start + service_times[prev_task-1] + travel
            return max(tw_lower[task_id-1], arrival)

    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [t for t in range(1, num_tasks + 1) if t not in served_tasks]
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix (only for unserved tasks)
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            # Basic geographic savings: Savings = d(B,i) + d(j,B) - d(i,j)
            # Using a representative base (Base -1) for global sorting
            s_val = time_matrix.get(f"-1_{i}", 0) + time_matrix.get(f"{j}_{num_tasks+1}", 0) - time_matrix.get(f"{i}_{j}", 999)
            if s_val > 0:
                savings.append((s_val, i, j))
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Check Base Capacity (C7)
    base_usage = {b: 0 for b in range(-1, -num_bases - 1, -1)}
    for k, route in enumerate(current_sol.routes):
        if route:
            base_usage[tug_base_map[k]] += 1

    # 5. Iterative Selection
    # Strategy: Try to find a tugboat k that can serve task i then j
    for _, i, j in savings:
        for k in range(num_tugboats):
            route_k = current_sol.routes[k]
            if not route_k or route_k[-1] != i:
                continue
            
            # Check if task j is already served or if k can serve j
            if j in served_tasks: continue
            
            start_j = get_earliest_start(k, j)
            if start_j <= tw_upper[j-1]:
                # Check Fuel and HP
                if tug_hp[k] >= task_min_hp[j-1]:
                    if calculate_fuel(k, route_k, j, start_j) <= fuel_cap[k]:
                        return AppendTaskOperator(tugboat_ids=k, task_id=j, start_time=start_j), algorithm_data

    # 6. Fallback: Systematic Insertion (Handling Collaborative Needs)
    unserved_tasks.sort(key=lambda x: tw_lower[x-1])
    for task_id in unserved_tasks:
        # Find all tugboats that can reach this task within time window and fuel limits
        candidates = []
        for k in range(num_tugboats):
            # Check Base Capacity if tugboat is currently unused
            if not current_sol.routes[k]:
                if base_usage[tug_base_map[k]] >= base_caps[abs(tug_base_map[k])-1]:
                    continue
            
            e_start = get_earliest_start(k, task_id)
            if e_start <= tw_upper[task_id-1]:
                if calculate_fuel(k, current_sol.routes[k], task_id, e_start) <= fuel_cap[k]:
                    candidates.append((k, e_start))
        
        if not candidates: continue
        
        # Sort candidates by earliest start time
        candidates.sort(key=lambda x: x[1])
        
        # Try to satisfy HP requirement
        selected_tugs = []
        total_hp = 0.0
        max_start = 0.0
        
        for k, start_t in candidates:
            selected_tugs.append(k)
            total_hp += tug_hp[k]
            max_start = max(max_start, start_t)
            
            if total_hp >= task_min_hp[task_id-1]:
                # Final feasibility check: can all tugboats make it by max_start?
                final_tugs = []
                for tug_check in selected_tugs:
                    # Re-verify fuel with the synchronized start time
                    if calculate_fuel(tug_check, current_sol.routes[tug_check], task_id, max_start) <= fuel_cap[tug_check]:
                        final_tugs.append(tug_check)
                
                # Check if the filtered list still meets HP and Max Tug constraints
                if sum(tug_hp[t] for t in final_tugs) >= task_min_hp[task_id-1] and len(final_tugs) <= task_max_tugs[task_id-1]:
                    return AppendTaskOperator(tugboat_ids=final_tugs, task_id=task_id, start_time=max_start), algorithm_data
                break

    return None, algorithm_data
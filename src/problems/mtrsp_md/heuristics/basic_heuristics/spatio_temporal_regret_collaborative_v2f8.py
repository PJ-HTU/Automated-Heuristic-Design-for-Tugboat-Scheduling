import random

def spatio_temporal_regret_collaborative_v2f8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Improved Spatio-Temporal Regret heuristic with strict feasibility checks for:
    - Minimum Horsepower (HP) requirements (supports multi-tugboat assignment)
    - Fuel capacity constraints
    - Return-to-base timing and base-specific constraints
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    base_assignments = problem_state['tugboat_base_assignment']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    horizon = problem_state['planning_horizon']

    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks]
    
    # If no tasks are unassigned, the solution might be complete or we need to ruin it
    if not unassigned_tasks:
        return None, algorithm_data

    best_operator = None
    max_regret = -1.0

    # We evaluate unassigned tasks to find the one with the highest "regret"
    # To keep it efficient, we sample a subset of unassigned tasks if the list is huge
    sample_tasks = random.sample(unassigned_tasks, min(len(unassigned_tasks), 15))

    for task_id in sample_tasks:
        valid_insertions = [] # List of (cost, tugboat_id, pos, start_time)
        
        req_hp = task_min_hp[task_id - 1]
        max_allowed_vessels = task_max_tugs[task_id - 1]
        
        for k in range(num_tugboats):
            # Check if this single tugboat can satisfy HP? 
            # (Simplification: We look for the best single-tugboat insertion first)
            if tug_hp[k] < req_hp and max_allowed_vessels == 1:
                continue
            
            route = current_sol.routes[k]
            base_idx = base_assignments[k] # e.g., -1
            base_dest_node = num_tasks + abs(base_idx)
            
            for pos in range(len(route) + 1):
                # 1. Arrival Time Calculation
                if pos == 0:
                    prev_node = str(base_idx)
                    prev_finish = 0.0
                else:
                    prev_node = str(route[pos-1])
                    prev_finish = current_sol.task_start_times[route[pos-1]] + serv_time[route[pos-1]-1]
                
                arrival_time = prev_finish + time_matrix.get(f"{prev_node}_{task_id}", 999.0)
                start_time = max(arrival_time, tw_lower[task_id-1])
                
                # Feasibility: Time Window
                if start_time > tw_upper[task_id-1]: continue
                
                # Feasibility: Next Task in Route
                finish_time = start_time + serv_time[task_id-1]
                if pos < len(route):
                    next_node = route[pos]
                    if finish_time + time_matrix.get(f"{task_id}_{next_node}", 999.0) > current_sol.task_start_times[next_node]:
                        continue
                    final_task = route[-1]
                    last_finish = current_sol.task_start_times[final_task] + serv_time[final_task-1]
                else:
                    last_finish = finish_time
                
                # Feasibility: Return to Base
                if last_finish + time_matrix.get(f"{route[-1] if pos < len(route) else task_id}_{base_dest_node}", 999.0) > horizon:
                    continue

                # Feasibility: Fuel Check (Approximation)
                # We calculate service fuel + transit fuel for the new modified route
                # This is critical for preventing infeasible assignments
                temp_route = route[:pos] + [task_id] + route[pos:]
                total_fuel = 0.0
                curr_node = str(base_idx)
                curr_time = 0.0
                
                fuel_feasible = True
                for node in temp_route:
                    d_time = time_matrix.get(f"{curr_node}_{node}", 999.0)
                    total_fuel += d_time * beta[k] * tug_hp[k] # Travel to task
                    total_fuel += serv_time[node-1] * alpha[k] * tug_hp[k] # Service
                    curr_node = str(node)
                
                total_fuel += time_matrix.get(f"{curr_node}_{base_dest_node}", 999.0) * beta[k] * tug_hp[k]
                if total_fuel > fuel_cap[k]:
                    fuel_feasible = False
                
                if not fuel_feasible: continue

                # Cost function: Travel time + HP efficiency
                cost = time_matrix.get(f"{prev_node}_{task_id}", 999.0) + (tug_hp[k] / (req_hp + 1e-6))
                valid_insertions.append((cost, k, pos, start_time))

        if not valid_insertions:
            continue
            
        valid_insertions.sort(key=lambda x: x[0])
        
        # Collaborative Check: If best tugboat doesn't meet HP, we need a different operator
        # For simplicity in this heuristic, we prioritize tasks that can be served by the best available tugboat
        best_k = valid_insertions[0][1]
        if tug_hp[best_k] < req_hp:
            # Try to find a second tugboat (Collaborative)
            # To keep it simple and feasible, we only commit if the single tugboat works or 
            # we rely on the hyper-heuristic to combine tasks later. 
            # Here we skip tasks we can't solve with one tugboat to ensure feasibility of the returned operator.
            if max_allowed_vessels == 1: continue
            # Look for a teammate
            teammate = None
            for ins in valid_insertions[1:]:
                if tug_hp[best_k] + tug_hp[ins[1]] >= req_hp:
                    teammate = ins
                    break
            if teammate:
                regret = 0 # High priority
                if regret > max_regret:
                    max_regret = 999 # Priority for collaborative
                    best_operator = InsertTaskOperator(
                        tugboat_ids=[best_k, teammate[1]],
                        task_id=task_id,
                        positions=[valid_insertions[0][2], teammate[2]],
                        start_time=max(valid_insertions[0][3], teammate[3])
                    )
        else:
            # Standard Regret-2 calculation
            regret = valid_insertions[1][0] - valid_insertions[0][0] if len(valid_insertions) > 1 else 50.0
            if regret > max_regret:
                max_regret = regret
                best_operator = InsertTaskOperator(
                    tugboat_ids=[best_k],
                    task_id=task_id,
                    positions=[valid_insertions[0][2]],
                    start_time=valid_insertions[0][3]
                )

    return best_operator, algorithm_data
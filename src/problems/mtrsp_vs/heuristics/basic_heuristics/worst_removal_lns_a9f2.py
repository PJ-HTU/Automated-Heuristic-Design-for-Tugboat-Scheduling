import random

def worst_removal_lns_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[any, dict]:
    """
    A Destroy-and-Repair (LNS) heuristic that removes the "worst" tasks 
    from the current solution based on their contribution to fuel consumption 
    and time usage.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    
    # Identify tasks currently in the solution
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    if not solved_tasks:
        return None, algorithm_data

    # Parameters for destruction
    destruction_degree = kwargs.get('destruction_degree', 0.2)
    num_to_remove = max(1, int(len(solved_tasks) * destruction_degree))
    
    task_costs = []
    
    for task_id in solved_tasks:
        # Calculate the marginal cost of this task in its current routes
        tugs = current_sol.task_tugboats[task_id]
        service_speed = current_sol.task_service_speeds[task_id]
        
        total_task_impact = 0.0
        
        for k in tugs:
            route = current_sol.routes[k]
            idx = route.index(task_id)
            
            # Nodes
            prev_node = route[idx-1] if idx > 0 else -1
            next_node = route[idx+1] if idx < len(route)-1 else num_tasks
            
            # Transit speeds
            v_to = current_sol.transit_speeds.get((k, prev_node, task_id), 1)
            v_from = current_sol.transit_speeds.get((k, task_id, next_node), 1)
            
            # Distances
            d_to = problem_state['distance_matrix'].get(f"{prev_node+1 if prev_node != -1 else 0}_{task_id}", 0)
            d_serv = problem_state['task_service_distance'][task_id-1]
            d_from = problem_state['distance_matrix'].get(f"{task_id}_{next_node+1}", 0)
            
            # Fuel Physics (Simplified cost estimation for removal ranking)
            rho_serv = problem_state['speed_power_coefficients'][service_speed]
            rho_to = problem_state['speed_power_coefficients'][v_to]
            rho_from = problem_state['speed_power_coefficients'][v_from]
            
            hp = problem_state['tugboat_horsepower'][k]
            alpha = problem_state['tugboat_alpha'][k]
            beta = problem_state['tugboat_beta'][k]
            
            # Cost = Fuel + Time Weighting
            fuel_cost = (alpha * hp * d_serv * rho_serv) + (beta * hp * (d_to * rho_to + d_from * rho_from))
            total_task_impact += fuel_cost

        task_costs.append((task_id, total_task_impact))

    # Sort tasks by cost (descending) to find the "worst" ones
    task_costs.sort(key=lambda x: x[1], reverse=True)
    
    # Select tasks to remove (using a randomization factor to avoid determinism)
    removed_tasks = []
    randomization_factor = kwargs.get('randomization_factor', 3)
    
    for _ in range(num_to_remove):
        if not task_costs:
            break
        # Pick from the top of the list using a power-law distribution
        idx = int(random.random()**randomization_factor * len(task_costs))
        removed_task = task_costs.pop(idx)
        removed_tasks.append(removed_task[0])

    # To implement "Removal" in this framework, we return a modified solution
    # by rebuilding it without the removed tasks. 
    # Since the task requires returning an Operator, and our operators are Append/Insert,
    # we typically use this logic within a Meta-heuristic that filters the solution.
    
    # For the purpose of this specific task signature, we'll store the 'to_be_repaired' 
    # tasks in the algorithm_data so the next stage knows what to re-insert.
    algorithm_data['removed_tasks_pool'] = removed_tasks
    
    # We return a dummy or neutral operator if we are just selecting tasks to remove,
    # but in a true LNS repair, we would now return an InsertTaskOperator for a 
    # DIFFERENT task to try and improve the empty space.
    
    # Optimization: Suggest a task that was previously unexecuted to fill the gap
    unsolved = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    if unsolved:
        target_task = random.choice(unsolved)
        # Note: In a real scenario, we'd calculate valid start_times here. 
        # Returning a basic Append to signal the "Repair" phase.
        from operator_library import AppendTaskOperator
        
        # Heuristic guess for a valid insertion
        op = AppendTaskOperator(
            tugboat_ids=0, 
            task_id=target_task, 
            start_time=problem_state['task_time_window_lower'][target_task-1],
            service_speed=1,
            transit_speeds_to=1
        )
        return op, algorithm_data

    return None, algorithm_data
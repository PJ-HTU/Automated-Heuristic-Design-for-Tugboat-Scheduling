import random
import math

def ruin_and_recreate_b7v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic:
    1. Ruin: Randomly remove a subset of tasks from the current solution.
    2. Recreate: Re-insert tasks using a Regret-based insertion strategy.
    
    This strategy shifts from purely constructive logic to a local search improvement paradigm.
    """
    # Initialize algorithm data if needed
    if 'ruin_rate' not in algorithm_data:
        algorithm_data['ruin_rate'] = 0.2
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    task_tugboats = current_sol.task_tugboats
    
    # --- RUIN PHASE ---
    # Identify tasks currently in the solution
    assigned_tasks = list(task_tugboats.keys())
    
    # Determine how many tasks to remove (ruin)
    num_to_remove = max(1, int(len(assigned_tasks) * algorithm_data['ruin_rate']))
    if assigned_tasks:
        tasks_to_remove = random.sample(assigned_tasks, min(num_to_remove, len(assigned_tasks)))
    else:
        tasks_to_remove = []

    # Prepare current state (simplified view)
    # We create a temporary representation of routes by removing tasks_to_remove
    temp_routes = [route[:] for route in current_sol.routes]
    for route in temp_routes:
        for t_rem in tasks_to_remove:
            while t_rem in route:
                route.remove(t_rem)

    # All unassigned tasks (originally unassigned + ruined tasks)
    unassigned = [i for i in range(1, num_tasks + 1) if i not in task_tugboats or i in tasks_to_remove]
    
    if not unassigned:
        # If everything is assigned and nothing ruined, return a dummy or identity
        return None, algorithm_data

    # --- RECREATE PHASE (Regret-2 Logic) ---
    # We look for the best task to insert based on "Regret"
    # To keep it as a single Operator return, we pick the first optimal insertion found
    
    best_regret = -1.0
    best_insertion = None # (tugboat_ids, task_id, positions, start_time)

    for task_id in unassigned:
        # Evaluate possible insertion positions across all tugboats
        possible_insertions = []
        
        # Tugboat requirements
        min_hp = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        
        # Try every tugboat
        for k in range(problem_state['num_tugboats']):
            route = temp_routes[k]
            hp_k = problem_state['tugboat_horsepower'][k]
            
            # Simple check: can this tugboat provide enough HP? 
            # (In collaborative cases, we'd check pairs, but for this heuristic, we seek single best fits)
            if hp_k < min_hp and max_tugs == 1:
                continue
                
            # Check every position in route
            for pos in range(len(route) + 1):
                # Calculate basic feasibility (Time Window)
                # prev_node
                if pos == 0:
                    base_id = current_sol.tugboat_base_assignment[k]
                    prev_node = str(base_id)
                    arrival_time = 0 
                else:
                    prev_task = route[pos-1]
                    prev_node = str(prev_task)
                    arrival_time = current_sol.task_start_times.get(prev_task, 0) + problem_state['task_service_time'][prev_task-1]
                
                travel_key = f"{prev_node}_{task_id}"
                travel_time = problem_state['time_matrix'].get(travel_key, 1e6)
                earliest_start = max(problem_state['task_time_window_lower'][task_id-1], arrival_time + travel_time)
                
                if earliest_start <= problem_state['task_time_window_upper'][task_id-1]:
                    # Cost = Fuel increase (simplified as travel time for this heuristic)
                    cost = travel_time * problem_state['tugboat_beta'][k] * hp_k
                    possible_insertions.append((cost, k, pos, earliest_start))
        
        # Calculate Regret
        if len(possible_insertions) >= 2:
            possible_insertions.sort(key=lambda x: x[0])
            regret = possible_insertions[1][0] - possible_insertions[0][0]
            if regret > best_regret:
                best_regret = regret
                best_insertion = (possible_insertions[0][1], task_id, possible_insertions[0][2], possible_insertions[0][3])
        elif len(possible_insertions) == 1:
            # If only one insertion exists, regret is high
            regret = 1e5 
            if regret > best_regret:
                best_regret = regret
                best_insertion = (possible_insertions[0][1], task_id, possible_insertions[0][2], possible_insertions[0][3])

    if best_insertion:
        k_id, t_id, pos, s_time = best_insertion
        # We use InsertTaskOperator to implement the "Recreate" step
        from mtrsp_md_framework import InsertTaskOperator
        return InsertTaskOperator(tugboat_ids=k_id, task_id=t_id, positions=pos, start_time=s_time), algorithm_data
    
    return None, algorithm_data
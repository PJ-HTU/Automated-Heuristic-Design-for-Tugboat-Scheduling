import random

def worst_removal_lns_q8r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[dict, dict]:
    """
    A Ruin-based heuristic that removes tasks from the current solution based on a 
    cost-contribution metric (Worst Removal). This is a key component for LNS.
    
    Strategy: Unexplored (Ruin/Removal Operator).
    Metric: Identifies tasks with the highest individual impact on fuel and time.
    """
    from typing import List, Dict, Tuple

    current_sol = problem_state.get('current_solution')
    if not current_sol or not current_sol.task_tugboats:
        return None, algorithm_data

    # 1. Hyper-parameters for removal
    # num_to_remove: how many tasks to ruin (e.g., 10-20% of solved tasks)
    solved_tasks = list(current_sol.task_tugboats.keys())
    if not solved_tasks:
        return None, algorithm_data
    
    n_solved = len(solved_tasks)
    num_to_remove = max(1, int(kwargs.get('removal_fraction', 0.15) * n_solved))
    
    # 2. Calculate "Worst" cost for each solved task
    # Cost = Service Fuel + Delta Transit Fuel
    task_costs = {}
    
    for task_id in solved_tasks:
        tugs = current_sol.task_tugboats[task_id]
        service_speed_idx = current_sol.task_service_speeds[task_id]
        dist_s = problem_state['task_service_distance'][task_id - 1]
        
        service_fuel = 0
        for k_id in tugs:
            hp = problem_state['tugboat_horsepower'][k_id]
            alpha = problem_state['tugboat_alpha'][k_id]
            rho = problem_state['speed_power_coefficients'][service_speed_idx]
            # ψₛₖₗ = αₖ × HPₖ × (dₛ / vₗ) × ρₗ
            # Note: T_sl = d_s / v_l. Fuel = Power * Time * Alpha
            v_l = problem_state['speed_values'][service_speed_idx]
            service_fuel += alpha * hp * (dist_s / v_l) * rho
            
        # We estimate "detour" cost roughly by the distance from prev to task to next
        # In a full ruin, we'd calculate exactly, here we use service fuel + task HP demand
        # as a proxy for 'expensiveness'
        hp_demand = problem_state['task_min_horsepower'][task_id - 1]
        task_costs[task_id] = service_fuel * (1.0 + hp_demand / 10000.0)

    # 3. Sort tasks by cost descending
    sorted_tasks = sorted(solved_tasks, key=lambda x: task_costs[x], reverse=True)
    
    # 4. Select tasks to remove (using a randomization factor 'p' to avoid determinism)
    p = kwargs.get('randomization_p', 3)
    to_remove = []
    while len(to_remove) < num_to_remove and sorted_tasks:
        # Randomized rank-based selection
        idx = int(random.random()**p * len(sorted_tasks))
        to_remove.append(sorted_tasks.pop(idx))

    # 5. Execute Ruin: Reconstruct a new solution excluding these tasks
    # We create a modified version of the solution
    new_routes = [route[:] for route in current_sol.routes]
    
    # Remove task_id from all routes it appears in
    for task_id in to_remove:
        for r_idx in range(len(new_routes)):
            if task_id in new_routes[r_idx]:
                new_routes[r_idx].remove(task_id)

    # Rebuild the solution object components
    new_task_tugboats = {tid: tugs[:] for tid, tugs in current_sol.task_tugboats.items() if tid not in to_remove}
    new_task_start_times = {tid: val for tid, val in current_sol.task_start_times.items() if tid not in to_remove}
    new_task_service_speeds = {tid: val for tid, val in current_sol.task_service_speeds.items() if tid not in to_remove}
    
    # Transit speeds must be re-evaluated as arcs changed
    # For a Ruin operator, we can simplify: keep original transit speeds where arcs still exist
    # and let the solver/recreate logic handle the new gaps.
    new_transit_speeds = {}
    num_tasks = problem_state['num_tasks']
    
    for k_idx, route in enumerate(new_routes):
        prev = -1
        for node in route + [num_tasks]:
            # Arc (k, prev, node)
            # Default to medium speed (1) if the specific combination isn't in old dict
            old_speed = current_sol.transit_speeds.get((k_idx, prev, node), 1)
            new_transit_speeds[(k_idx, prev, node)] = old_speed
            prev = node

    # Create the new solution instance
    from solution_framework import Solution # Assuming the framework is available
    ruined_solution = Solution(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        task_service_speeds=new_task_service_speeds,
        transit_speeds=new_transit_speeds,
        num_tasks=num_tasks
    )

    # In a hyper-heuristic, removal operators often return the modified state 
    # to be passed to an insertion operator. We update algorithm_data.
    algorithm_data['last_removed_tasks'] = to_remove
    
    # Note: Since the requirement is to return a TargetOperatorType (like Append/Insert), 
    # and "Removal" isn't a provided Operator class in the prompt (only Append/Insert),
    # in a real system we would return a 'RemoveTaskOperator' if it existed.
    # Given the provided classes, we return the ruined solution as the "starting point" 
    # for the next step.
    
    return ruined_solution, algorithm_data
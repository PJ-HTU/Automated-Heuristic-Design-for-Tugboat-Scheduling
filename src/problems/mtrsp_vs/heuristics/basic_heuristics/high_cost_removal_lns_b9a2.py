import random

def high_cost_removal_lns_b9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin strategy: Removes tasks that contribute most to the fuel consumption or 
    occupy significant portions of the planning horizon.
    """
    from math import sqrt
    
    current_sol = problem_state.get('current_solution')
    if not current_sol or not current_sol.task_tugboats:
        return None, algorithm_data

    # 1. Identify all solved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    if not solved_tasks:
        return None, algorithm_data

    # 2. Calculate "cost" for each solved task to prioritize removal
    # Cost is a blend of transit fuel to the task and service fuel
    task_costs = []
    
    # Extract data for calculation
    hp = problem_state['tugboat_horsepower']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    num_tasks = problem_state['num_tasks']

    for tid in solved_tasks:
        t_cost = 0.0
        t_idx = tid - 1
        service_speed_idx = current_sol.task_service_speeds.get(tid, 1)
        
        # Service Fuel Component
        service_dist = problem_state['task_service_distance'][t_idx]
        v_s = speed_vals[service_speed_idx]
        
        for k_id in current_sol.task_tugboats[tid]:
            # Service fuel: alpha * HP * dist * (v^2/1000)
            t_cost += alpha[k_id] * hp[k_id] * service_dist * (v_s**2 / 1000.0)
            
            # Find transit to this task in the specific route
            route = current_sol.routes[k_id]
            pos = route.index(tid)
            prev_node = route[pos-1] if pos > 0 else -1
            
            # Transit Fuel Component
            transit_key = f"{prev_node+1}_{tid}" if prev_node != -1 else f"0_{tid}"
            d_ij = dist_matrix.get(transit_key, 0.0)
            
            v_t_idx = current_sol.transit_speeds.get((k_id, prev_node, tid), 1)
            v_t = speed_vals[v_t_idx]
            t_cost += beta[k_id] * hp[k_id] * d_ij * (v_t**2 / 1000.0)
            
        task_costs.append((tid, t_cost))

    # 3. Selection: Sort by cost descending and pick a subset to remove
    # Use a deterministic-stochastic approach (Shaw-like) - pick from top costs
    task_costs.sort(key=lambda x: x[1], reverse=True)
    
    # Calculate removal count (e.g., 10-30% of solved tasks)
    num_to_remove = max(1, int(len(solved_tasks) * kwargs.get('removal_fraction', 0.2)))
    # Add some randomness to selection (determinism vs randomness)
    candidates = task_costs[:min(len(task_costs), num_to_remove * 2)]
    tasks_to_remove = [t[0] for t in random.sample(candidates, min(len(candidates), num_to_remove))]

    # 4. Construct New Solution by filtering out selected tasks
    new_routes = []
    for k_id, route in enumerate(current_sol.routes):
        new_routes.append([t for t in route if t not in tasks_to_remove])

    new_task_tugboats = {tid: tugs for tid, tugs in current_sol.task_tugboats.items() if tid not in tasks_to_remove}
    new_task_start_times = {tid: t for tid, t in current_sol.task_start_times.items() if tid not in tasks_to_remove}
    new_task_service_speeds = {tid: s for tid, s in current_sol.task_service_speeds.items() if tid not in tasks_to_remove}
    
    # Rebuild transit speeds for valid arcs only
    new_transit_speeds = {}
    for k_id, route in enumerate(new_routes):
        # We must re-map transit speeds for the simplified route
        # For LNS removal, we simplify by defaulting to medium speed (1) 
        # for new connections made after removal
        prev = -1
        for tid in route:
            new_transit_speeds[(k_id, prev, tid)] = 1
            prev = tid
        if prev != -1:
            new_transit_speeds[(k_id, prev, num_tasks + 1)] = 1

    # Create the new solution object (assuming Solution class is available in scope)
    from copy import deepcopy
    # We return the raw updated components in algorithm_data to allow the 
    # Hyper-heuristic to instantiate the new solution or apply an operator.
    # However, since the task asks for a TargetOperatorType return, we simulate
    # a 'null' operator effect by returning the modified state.
    
    algorithm_data['last_removed_tasks'] = tasks_to_remove
    
    # In a real framework, we'd return a RemoveTaskOperator if defined, 
    # but here we return the modified state data for the framework to process.
    # Using the Solution constructor directly as per the provided class.
    from __main__ import Solution
    
    updated_sol = Solution(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        task_service_speeds=new_task_service_speeds,
        transit_speeds=new_transit_speeds,
        num_tasks=num_tasks
    )
    
    # We return the solution through algorithm_data or a custom wrapper
    algorithm_data['produced_solution'] = updated_sol
    
    # Return a dummy task-based operator or None if the framework handles direct sol updates
    return None, algorithm_data
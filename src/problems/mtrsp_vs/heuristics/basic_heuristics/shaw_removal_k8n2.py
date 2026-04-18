import numpy as np
import random

def shaw_removal_k8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Implements a Shaw Removal Operator (part of LNS) to destroy portions of the current solution.
    Strategy: Unexplored - Large Neighborhood Search (LNS) removal based on relatedness.
    
    Relatedness is calculated based on:
    1. Distance (geographical proximity)
    2. Time (start time similarity)
    3. Resource (horsepower demand similarity)
    """
    from copy import deepcopy

    # 1. Initialize variables and parameters
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    
    # Hyperparameters for relatedness calculation
    phi = kwargs.get('shaw_phi', 9.0)   # Distance weight
    chi = kwargs.get('shaw_chi', 3.0)   # Time weight
    psi = kwargs.get('shaw_psi', 2.0)   # HP demand weight
    p_determinism = kwargs.get('shaw_p', 6) # Determinism (higher = more deterministic)
    
    # Number of tasks to remove (typically 10-25% of solved tasks)
    solved_tasks = list(current_sol.task_tugboats.keys())
    if not solved_tasks:
        return None, algorithm_data
        
    n_remove = max(1, min(len(solved_tasks), int(len(solved_tasks) * 0.2)))
    
    # 2. Pre-calculate normalized distances and requirements
    def get_dist(i, j):
        key = f"{i}_{j}"
        return dist_matrix.get(key, 100.0)

    # 3. Select a seed task randomly
    removed_tasks = [random.choice(solved_tasks)]
    
    # 4. Iteratively remove tasks based on relatedness to the already removed set
    while len(removed_tasks) < n_remove:
        seed = random.choice(removed_tasks)
        candidates = [t for t in solved_tasks if t not in removed_tasks]
        
        relatedness = []
        for j in candidates:
            # Distance relatedness (normalized)
            d_ij = get_dist(seed, j)
            # Time relatedness
            t_ij = abs(current_sol.task_start_times[seed] - current_sol.task_start_times[j])
            # Demand relatedness
            h_ij = abs(problem_state['task_min_horsepower'][seed-1] - problem_state['task_min_horsepower'][j-1])
            
            # Relatedness measure (lower is more related)
            r = phi * d_ij + chi * t_ij + psi * h_ij
            relatedness.append((j, r))
        
        # Sort candidates by relatedness
        relatedness.sort(key=lambda x: x[1])
        
        # Randomized selection (controlled by p_determinism)
        idx = int(random.random()**p_determinism * len(relatedness))
        removed_tasks.append(relatedness[idx][0])

    # 5. Execute the removal (Modify the Solution object)
    # Since the task asks for an Operator, and we need to remove, 
    # we construct a new solution state omitting the selected tasks.
    
    new_routes = []
    for route in current_sol.routes:
        new_routes.append([t for t in route if t not in removed_tasks])
    
    new_task_tugboats = {t: tugs for t, tugs in current_sol.task_tugboats.items() if t not in removed_tasks}
    new_task_start_times = {t: time for t, time in current_sol.task_start_times.items() if t not in removed_tasks}
    new_task_service_speeds = {t: s for t, s in current_sol.task_service_speeds.items() if t not in removed_tasks}
    
    # Rebuild transit speeds for valid arcs
    new_transit_speeds = {}
    for k, route in enumerate(new_routes):
        if not route: continue
        # Depot to first
        first = route[0]
        new_transit_speeds[(k, -1, first)] = 1 # Default medium
        # Between tasks
        for i in range(len(route)-1):
            new_transit_speeds[(k, route[i], route[i+1])] = 1
        # Last to depot
        last = route[-1]
        new_transit_speeds[(k, last, num_tasks)] = 1

    # Create the new solution
    from main import Solution # Assuming Solution is in scope
    destroyed_sol = Solution(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        task_service_speeds=new_task_service_speeds,
        transit_speeds=new_transit_speeds,
        num_tasks=num_tasks
    )

    # Return the new solution wrapped in an algorithm data update or a custom operator
    # In this specific framework, we return a "NullOperator" or similar if we've already modified the state,
    # but to follow the task's flow, we signal the removed tasks to the repair phase.
    algorithm_data['last_removed_tasks'] = removed_tasks
    
    # We return the solution directly as we have performed a 'Destroy' modification
    # In a real hyper-heuristic, this would be followed by a Repair Heuristic.
    return destroyed_sol, algorithm_data
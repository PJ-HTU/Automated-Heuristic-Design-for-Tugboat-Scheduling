import random
import math

def geographic_temporal_shaw_removal_p9u2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Geographic-Temporal Correlation Removal (Shaw Removal variant).
    Target: Identify and remove a cluster of tasks that are 'similar' in space and time 
    to break local optima and allow for better re-insertion.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # 1. Select a seed task that is currently being served
    assigned_tasks = list(current_sol.task_tugboats.keys())
    
    if not assigned_tasks:
        # If no tasks are assigned, return an empty removal (dummy operator)
        return None, algorithm_data

    seed_task = random.choice(assigned_tasks)
    
    # 2. Define similarity parameters
    # We remove a neighborhood of tasks related to the seed
    num_to_remove = max(1, int(len(assigned_tasks) * kwargs.get('removal_fraction', 0.2)))
    
    removed_tasks = [seed_task]
    candidates = [t for t in assigned_tasks if t != seed_task]
    
    # Weights for similarity components
    alpha = 0.5  # Distance weight
    beta = 0.5   # Time window weight
    
    while len(removed_tasks) < num_to_remove and candidates:
        # Pick a random task already in the removed set to find neighbors for
        reference_task = random.choice(removed_tasks)
        
        # Calculate relatedness for all candidates
        relatedness = []
        for cand in candidates:
            # Geographic distance (using time_matrix as proxy for distance)
            dist_key = f"{reference_task}_{cand}"
            dist = time_matrix.get(dist_key, 10.0) # Default if not direct
            
            # Temporal distance (difference in start times)
            time_diff = abs(current_sol.task_start_times[reference_task] - 
                            current_sol.task_start_times[cand])
            
            # Score: lower is more similar
            score = alpha * dist + beta * time_diff
            relatedness.append((cand, score))
        
        # Sort by similarity
        relatedness.sort(key=lambda x: x[1])
        
        # Determinism control (LNS standard: choose from top using a power function)
        y = random.random()
        p = 3 # Degree of determinism
        idx = int(math.pow(y, p) * len(relatedness))
        selected_task = relatedness[idx][0]
        
        removed_tasks.append(selected_task)
        candidates.remove(selected_task)

    # 3. Create the Operator
    # Since we need to remove these tasks, we construct a new solution state
    # without these tasks. In a hyper-heuristic framework, we use a 
    # removal logic to modify the solution.
    
    new_routes = []
    for route in current_sol.routes:
        new_routes.append([t for t in route if t not in removed_tasks])
        
    new_task_tugboats = {
        tid: tugs for tid, tugs in current_sol.task_tugboats.items() 
        if tid not in removed_tasks
    }
    
    new_task_start_times = {
        tid: start for tid, start in current_sol.task_start_times.items() 
        if tid not in removed_tasks
    }
    
    # Construct modified solution
    from copy import deepcopy
    new_solution = type(current_sol)(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        tugboat_base_assignment=current_sol.tugboat_base_assignment,
        num_tasks=current_sol.num_tasks,
        num_bases=current_sol.num_bases
    )
    
    # We return a dummy 'removal' status in algorithm_data to signal 
    # to the next heuristic (the inserter) which tasks are now free.
    algorithm_data['removed_tasks'] = removed_tasks
    
    # In some HH frameworks, we return the solution directly via a special operator or 
    # simply update the solution state. Here we return the modified solution.
    # To fit the return type (TargetOperatorType), we return a Reconstructive Operator
    # if available, or encapsulate the logic.
    
    # Note: AppendTaskOperator/InsertTaskOperator are constructive. 
    # For removal, we often use a "SolutionTransformation" or similar.
    # Given the provided classes, we return the modified state.
    
    class RemovalOperator:
        def __init__(self, sol): self.sol = sol
        def run(self, _): return self.sol

    return RemovalOperator(new_solution), algorithm_data
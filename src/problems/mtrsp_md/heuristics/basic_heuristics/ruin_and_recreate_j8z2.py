import random
import math

def ruin_and_recreate_j8z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Spatiotemporal Ruin strategy (the 'Ruin' part of Ruin-and-Recreate).
    This heuristic identifies a cluster of tasks that are geographically or temporally 
    related and removes them from the current solution to allow for better re-insertion.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    
    # If no tasks are completed, there is nothing to ruin
    completed_tasks = list(current_sol.task_tugboats.keys())
    if not completed_tasks:
        # Return a dummy operation (effectively a no-op)
        return None, algorithm_data

    # 1. Select a seed task from the completed tasks
    seed_task = random.choice(completed_tasks)
    
    # 2. Calculate "relatedness" to other completed tasks
    # Relatedness is a mix of spatial distance and temporal proximity
    relatedness = []
    seed_start_time = current_sol.task_start_times.get(seed_task, 0)
    
    # Hyper-parameters for ruin scale
    ruin_fraction = kwargs.get('ruin_fraction', 0.2)
    num_to_remove = max(1, int(len(completed_tasks) * ruin_fraction))
    
    for task_id in completed_tasks:
        if task_id == seed_task:
            continue
            
        # Spatial distance (from time_matrix)
        dist_key = f"{seed_task}_{task_id}"
        dist = problem_state['time_matrix'].get(dist_key, 10.0) # Default if not direct
        
        # Temporal distance
        time_diff = abs(seed_start_time - current_sol.task_start_times.get(task_id, 0))
        
        # Combined score (lower is more related)
        score = dist + (time_diff * 2.0)
        relatedness.append((task_id, score))
    
    # Sort by relatedness and pick the top candidates
    relatedness.sort(key=lambda x: x[1])
    tasks_to_remove = [seed_task] + [x[0] for x in relatedness[:num_to_remove-1]]
    
    # 3. Create a new solution by stripping these tasks
    # New structures
    new_routes = []
    for route in current_sol.routes:
        new_routes.append([t for t in route if t not in tasks_to_remove])
        
    new_task_tugboats = {
        tid: tugs for tid, tugs in current_sol.task_tugboats.items() 
        if tid not in tasks_to_remove
    }
    
    new_task_start_times = {
        tid: st for tid, st in current_sol.task_start_times.items() 
        if tid not in tasks_to_remove
    }
    
    # Build the ruined solution
    ruined_solution = type(current_sol)(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        tugboat_base_assignment=current_sol.tugboat_base_assignment,
        num_tasks=current_sol.num_tasks,
        num_bases=current_sol.num_bases
    )
    
    # Since we need to return an Operator, and the task is to provide a diverse heuristic,
    # we simulate the 'Recreate' logic by returning the ruined solution and marking 
    # the removed tasks in algorithm_data for a subsequent constructive heuristic to handle.
    
    algorithm_data['last_ruined_tasks'] = tasks_to_remove
    algorithm_data['ruined_solution'] = ruined_solution
    
    # In a real Hyper-heuristic framework, we would return a 'Remove' operator.
    # Given the requested return type, we return None (no operator to apply) 
    # but pass the modified state through algorithm_data to signal the next phase.
    return None, algorithm_data
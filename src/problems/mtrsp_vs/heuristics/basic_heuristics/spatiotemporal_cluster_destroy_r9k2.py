import random
from typing import List, Dict, Tuple, Union, Optional

def spatiotemporal_cluster_destroy_r9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Optional[object], dict]:
    """
    A Large Neighborhood Search (LNS) Destroy Operator.
    Strategy: Spatio-temporal clustering.
    Identifies a cluster of tasks based on distance and time window overlap and removes them 
    from the current solution to create a large "hole" for the repair phase.
    """
    current_sol = problem_state.get('current_solution')
    if not current_sol or not current_sol.task_tugboats:
        return None, algorithm_data

    # 1. Identify currently solved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    if not solved_tasks:
        return None, algorithm_data

    # 2. Select a 'seed' task randomly from the solved set
    seed_task = random.choice(solved_tasks)
    
    # 3. Parameters for clustering (can be tuned via algorithm_data)
    # Average number of tasks to destroy (e.g., 15-25% of solved tasks)
    num_to_destroy = max(1, int(len(solved_tasks) * algorithm_data.get('destroy_frac', 0.2)))
    
    # 4. Compute 'Relatedness' to seed task
    # Relatedness = w1 * distance + w2 * time_overlap
    relatedness = []
    dist_matrix = problem_state['distance_matrix']
    tw_lower = problem_state['task_time_window_lower']
    
    for task_id in solved_tasks:
        if task_id == seed_task:
            continue
            
        # Spatial distance (Exit of seed to Entrance of task_id)
        dist_key = f"{seed_task}_{task_id}"
        dist = dist_matrix.get(dist_key, problem_state['avg_intertask_dist'])
        
        # Temporal distance (Difference in time window starts)
        time_dist = abs(tw_lower[seed_task-1] - tw_lower[task_id-1])
        
        # Combined score (lower is more related)
        score = dist + (time_dist * 5.0) 
        relatedness.append((task_id, score))
    
    # Sort by proximity
    relatedness.sort(key=lambda x: x[1])
    tasks_to_remove = [seed_task] + [x[0] for x in relatedness[:num_to_destroy-1]]

    # 5. Execute Destruction
    # In this framework, a 'destruction' is represented by returning a new Solution
    # object where the specified tasks are absent from all routes and dictionaries.
    
    new_routes = []
    for route in current_sol.routes:
        new_routes.append([t for t in route if t not in tasks_to_remove])
        
    new_task_tugboats = {tid: tugs for tid, tugs in current_sol.task_tugboats.items() 
                         if tid not in tasks_to_remove}
    
    new_task_start_times = {tid: val for tid, val in current_sol.task_start_times.items() 
                            if tid not in tasks_to_remove}
    
    new_task_service_speeds = {tid: val for tid, val in current_sol.task_service_speeds.items() 
                               if tid not in tasks_to_remove}
    
    # Clean up transit speeds (remove arcs involving deleted tasks)
    new_transit_speeds = {}
    num_tasks = current_sol.num_tasks
    for (k, i, j), speed in current_sol.transit_speeds.items():
        # i and j are nodes: -1 (depot start), 1..num_tasks (tasks), num_tasks (depot end)
        # Check if i or j is one of the removed tasks
        if i in tasks_to_remove or j in tasks_to_remove:
            continue
        new_transit_speeds[(k, i, j)] = speed

    # Reconstruct arcs for the modified routes to ensure connectivity to depot
    for k, route in enumerate(new_routes):
        if not route:
            continue
        # Connect depot to first task
        # Note: We don't know the optimal speed here, so we default to medium (1)
        # LNS repair operators usually handle the speed optimization later.
        new_transit_speeds[(k, -1, route[0])] = 1
        # Connect intermediate tasks
        for idx in range(len(route)-1):
            new_transit_speeds[(k, route[idx], route[idx+1])] = 1
        # Connect last task to depot
        new_transit_speeds[(k, route[-1], num_tasks)] = 1

    # Create the new solution object
    # Assuming the Solution class is available in the global scope as per instructions
    from copy import deepcopy
    
    # In hyper-heuristic context, we often return an operator, 
    # but the prompt asks for a function that can return (Operator, data).
    # Since we performed a complex multi-task removal, we return None for Operator 
    # and pass the modified solution through algorithm_data or a custom wrapper if needed.
    # However, to fit the 'TargetOperatorType' requirement, we provide the modified solution.
    
    class DestroyResult:
        def __init__(self, sol): self.solution = sol
        def run(self, s): return self.solution

    destroyed_sol = type(current_sol)(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        task_service_speeds=new_task_service_speeds,
        transit_speeds=new_transit_speeds,
        num_tasks=num_tasks
    )

    algorithm_data['last_destroyed_tasks'] = tasks_to_remove
    
    return DestroyResult(destroyed_sol), algorithm_data
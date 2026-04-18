import random
import math

def cluster_ruin_and_recreate_v9z2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate (LNS) heuristic: Identifies a cluster of tasks to remove 
    based on proximity and fuel consumption, then relies on the hyper-heuristic 
    loop to re-insert them.
    
    Strategy: Ruin (Removal)
    Unexplored Strategy: Large-scale task clustering / Removal
    """
    current_sol = problem_state['current_solution']
    solved_tasks = list(current_sol.task_start_times.keys())
    
    if not solved_tasks:
        # If no tasks are solved, we cannot ruin anything. 
        # Return a dummy or a simple starting move if possible.
        return None, algorithm_data

    # 1. Select a seed task among the solved tasks
    seed_task = random.choice(solved_tasks)
    
    # 2. Calculate "relatedness" (Distance + Time) to other solved tasks
    # We want to remove a cluster of tasks that are geographically or temporally close
    relatedness = []
    dist_mat = problem_state['distance_matrix']
    
    for task_id in solved_tasks:
        if task_id == seed_task:
            continue
        
        # Distance between exit of task i and entrance of task j
        d_ij = dist_mat.get(f"{seed_task}_{task_id}", 100.0)
        d_ji = dist_mat.get(f"{task_id}_{seed_task}", 100.0)
        
        # Time difference
        dt = abs(current_sol.task_start_times[seed_task] - current_sol.task_start_times[task_id])
        
        # Relatedness score (lower is more related)
        score = min(d_ij, d_ji) + dt * 2.0 
        relatedness.append((task_id, score))
    
    # Sort by proximity/relatedness
    relatedness.sort(key=lambda x: x[1])
    
    # 3. Determine Ruin Size (e.g., 10-30% of solved tasks)
    ruin_count = max(1, int(len(solved_tasks) * 0.2))
    tasks_to_remove = [seed_task] + [task_id for task_id, _ in relatedness[:ruin_count-1]]
    
    # 4. Perform Ruin Operation
    # Since we need to return an Operator, and we only have Append/Insert,
    # we simulate the 'Recreate' by choosing one of the removed tasks 
    # and re-inserting it elsewhere, or we create a new solution 
    # excluding these tasks to let the hyper-heuristic handle them.
    
    # In this specific framework, if we want to "remove", we must 
    # generate a new Solution object manually because there is no "RemoveOperator".
    
    new_routes = [[] for _ in range(problem_state['num_tugboats'])]
    new_task_tugboats = {}
    new_task_start_times = {}
    new_task_service_speeds = {}
    new_transit_speeds = {}
    
    # Filter out ruined tasks
    for k, route in enumerate(current_sol.routes):
        clean_route = [t for t in route if t not in tasks_to_remove]
        new_routes[k] = clean_route
        
        # Rebuild transit speeds and timing for the remaining route
        prev_node = -1 # Depot
        for t_id in clean_route:
            # Keep original service speed and start time as a baseline
            new_task_tugboats.setdefault(t_id, []).append(k)
            new_task_start_times[t_id] = current_sol.task_start_times[t_id]
            new_task_service_speeds[t_id] = current_sol.task_service_speeds[t_id]
            
            # Keep transit speed from previous node
            speed = current_sol.transit_speeds.get((k, prev_node, t_id), 1)
            new_transit_speeds[(k, prev_node, t_id)] = speed
            prev_node = t_id
            
        # Add return to depot arc
        if clean_route:
            last_task = clean_route[-1]
            speed = current_sol.transit_speeds.get((k, last_task, problem_state['num_tasks']), 1)
            new_transit_speeds[(k, last_task, problem_state['num_tasks'])] = speed

    # Construct the ruined solution
    from copy import deepcopy
    # We define a helper to wrap the new state back into a Solution
    # Note: Solution class is assumed to be in the local scope per instructions
    ruined_solution = type(current_sol)(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        task_service_speeds=new_task_service_speeds,
        transit_speeds=new_transit_speeds,
        num_tasks=problem_state['num_tasks']
    )
    
    # 5. The "Recreate" logic: Pick one ruined task and try to insert it optimally
    # For the purpose of this operator-based task, we will return an InsertTaskOperator 
    # applied to the RUINED solution to re-insert one of the removed tasks.
    
    target_task = random.choice(tasks_to_remove)
    
    # Simple logic to find a valid insertion point for the target_task in the ruined_sol
    # We'll pick a tugboat that has enough HP
    valid_tugs = [k for k, hp in enumerate(problem_state['tugboat_horsepower']) 
                  if hp >= problem_state['task_min_horsepower'][target_task-1]]
    
    if not valid_tugs:
        return None, algorithm_data
    
    chosen_tug = random.choice(valid_tugs)
    # Insert at the end for simplicity in this move
    pos = len(new_routes[chosen_tug])
    
    from collections import namedtuple
    # Assuming InsertTaskOperator is available in the global namespace as per prompt
    operator = InsertTaskOperator(
        tugboat_ids=[chosen_tug],
        task_id=target_task,
        positions=[pos],
        start_time=problem_state['task_time_window_lower'][target_task-1],
        service_speed=1, # Medium
        transit_speeds_to=[1],
        transit_speeds_from=[1]
    )
    
    # Store the ruined solution in algorithm_data so the system can potentially use it
    # in the next iteration or the hyper-heuristic can decide to accept it.
    algorithm_data['last_ruined_tasks'] = tasks_to_remove
    
    return operator, algorithm_data
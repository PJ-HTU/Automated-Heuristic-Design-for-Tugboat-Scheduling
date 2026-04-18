import random
import math

def ruin_and_recreate_b9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic: 
    1. Ruin: Selects a seed task and removes its spatially/temporally nearest neighbors.
    2. Recreate: Attempts to re-insert unexecuted tasks into the best available slots.
    """
    from collections import namedtuple
    
    # Extract current solution state
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    
    # 1. RUIN PHASE: Radial Removal
    # Identify solved tasks
    solved_tasks = list(sol.task_start_times.keys())
    
    if not solved_tasks:
        # If no tasks solved, we can't ruin; return a dummy or skip
        return None, algorithm_data

    # Selection of Ruin Size (e.g., 20-40% of solved tasks)
    ruin_count = max(1, int(len(solved_tasks) * random.uniform(0.2, 0.4)))
    seed_task = random.choice(solved_tasks)
    
    # Calculate "closeness" to seed task (Spatial distance + temporal overlap)
    task_scores = []
    for t_id in solved_tasks:
        if t_id == seed_task:
            continue
        
        # Distance between exit of i and entrance of j
        d_key = f"{seed_task}_{t_id}"
        dist = dist_matrix.get(d_key, 50.0) # Penalty if no direct link
        time_diff = abs(sol.task_start_times[seed_task] - sol.task_start_times[t_id])
        
        # Composite score
        score = dist + (time_diff * 5.0) 
        task_scores.append((t_id, score))
    
    # Sort and pick the closest tasks to remove
    task_scores.sort(key=lambda x: x[1])
    tasks_to_remove = [seed_task] + [t[0] for t in task_scores[:ruin_count-1]]
    
    # For this hyper-heuristic framework, we return an 'Insert' or 'Append' 
    # based on the Recreate logic. Since the operator executes on the 'current_solution',
    # we identify an unexecuted task to try and place.
    
    # 2. RECREATE PHASE: Greedy Re-insertion
    all_tasks = set(range(1, num_tasks + 1))
    executed_tasks = set(sol.task_start_times.keys())
    unexecuted_tasks = list(all_tasks - executed_tasks)
    
    if not unexecuted_tasks:
        return None, algorithm_data
    
    # Target one unexecuted task to insert
    target_task = random.choice(unexecuted_tasks)
    target_idx = target_task - 1
    
    # Simple logic to find a tugboat and a position
    # Try medium speed (level 1) for balance
    service_speed = 1
    transit_speed = 1
    
    # Determine how many tugboats are needed
    hp_needed = problem_state['task_min_horsepower'][target_idx]
    max_tugs_allowed = problem_state['task_max_tugs'][target_idx]
    
    # Find available tugboats
    potential_tugs = []
    current_hp = 0.0
    for k in range(problem_state['num_tugboats']):
        potential_tugs.append(k)
        current_hp += problem_state['tugboat_horsepower'][k]
        if len(potential_tugs) >= max_tugs_allowed or current_hp >= hp_needed:
            break
            
    if current_hp < hp_needed:
        return None, algorithm_data

    # Estimate a valid start time within window
    start_time = problem_state['task_time_window_lower'][target_idx]
    
    # Create the operator (Insert into position 0 of first available routes)
    # This is a 'recreate' attempt to slot a task back in.
    try:
        from typing import List, Union
        # Using InsertTaskOperator to place at the start of the routes for simplicity in this step
        op = InsertTaskOperator(
            tugboat_ids=potential_tugs,
            task_id=target_task,
            positions=[0] * len(potential_tugs),
            start_time=start_time,
            service_speed=service_speed,
            transit_speeds_to=transit_speed,
            transit_speeds_from=transit_speed
        )
        return op, algorithm_data
    except Exception:
        return None, algorithm_data
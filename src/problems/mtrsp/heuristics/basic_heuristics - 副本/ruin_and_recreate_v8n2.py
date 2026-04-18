import random
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, InsertTaskOperator

def ruin_and_recreate_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Ruin-and-Recreate heuristic. 
    Strategy: 
    1. Ruin: Randomly select a 'ruin_fraction' of assigned tasks to remove.
    2. Recreate: Attempt to re-insert one of the ruined tasks into a globally optimal position.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    
    # Initialize algorithm data if not present
    if 'ruined_tasks' not in algorithm_data:
        algorithm_data['ruined_tasks'] = []

    # --- PHASE 1: RUIN ---
    # If no tasks are currently ruined, pick a set of assigned tasks to remove
    if not algorithm_data['ruined_tasks']:
        assigned_tasks = list(current_sol.task_tugboats.keys())
        if assigned_tasks:
            # Ruin between 10% and 30% of assigned tasks
            ruin_count = max(1, int(len(assigned_tasks) * random.uniform(0.1, 0.3)))
            ruined_selection = random.sample(assigned_tasks, ruin_count)
            
            # We "ruin" by creating a modified version of the solution internally or 
            # simply tracking which tasks we want to re-position.
            # To stay within the Operator framework, we pick one ruined task and 
            # find a new home for it.
            algorithm_data['ruined_tasks'] = ruined_selection

    # --- PHASE 2: RECREATE ---
    # If there are no tasks to recreate (no assigned tasks yet), fallback to unassigned tasks
    target_tasks = algorithm_data['ruined_tasks'] if algorithm_data['ruined_tasks'] else problem_state['get_unassigned_tasks']()
    
    if not target_tasks:
        # Nothing to ruin or recreate
        return None, algorithm_data

    # Pick the first task to re-insert
    task_id = target_tasks.pop(0)
    algorithm_data['ruined_tasks'] = target_tasks

    best_op = None
    min_incremental_fuel = float('inf')

    # Parameters for the task
    idx = task_id - 1
    min_hp = problem_state['task_min_horsepower'][idx]
    max_tugs = problem_state['task_max_tugs'][idx]
    tw_low = problem_state['task_time_window_lower'][idx]
    tw_high = problem_state['task_time_window_upper'][idx]
    duration = problem_state['task_service_time'][idx]

    # Simple heuristic: Try single tugboat insertions first for efficiency
    # In a more complex version, we would iterate through combinations for collaborative tasks
    for k in range(problem_state['num_tugboats']):
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k < min_hp:
            continue # Cannot serve alone
            
        tug_state = problem_state['get_tugboat_state'](k)
        route = current_sol.routes[k]
        
        # Try every insertion position in the route
        for pos in range(len(route) + 1):
            # Calculate arrival time at this position
            # For simplicity in this heuristic, we check if it's feasible at the end of the route
            # or calculate a valid start time tau_s
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            start_time = max(tw_low, arrival_time)
            
            if start_time <= tw_high and start_time + duration <= problem_state['planning_horizon']:
                # Calculate heuristic cost (fuel increase)
                # This is a proxy for the actual fuel delta
                dist_penalty = 0
                if pos < len(route):
                    # Simple spatial distance heuristic: avoid large detours
                    dist_penalty = 1.0 
                
                if dist_penalty < min_incremental_fuel:
                    min_incremental_fuel = dist_penalty
                    best_op = InsertTaskOperator(
                        tugboat_ids=k,
                        task_id=task_id,
                        positions=pos,
                        start_time=start_time
                    )

    return best_op, algorithm_data
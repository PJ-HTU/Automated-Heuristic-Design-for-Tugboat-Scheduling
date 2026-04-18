import random
import math

def shaw_removal_k9b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[object, dict]:
    """
    Implements the Shaw Removal heuristic (a Ruin strategy).
    It selects a seed task and removes 'related' tasks based on distance, time, and HP demand.
    This helps the hyper-heuristic escape local optima by clearing chunks of the schedule.
    """
    from abc import ABC, abstractmethod
    from typing import List, Dict, Tuple, Union, Optional

    # 1. Setup and identifying solved tasks
    current_sol = problem_state['current_solution']
    solved_tasks = list(current_sol.task_start_times.keys())
    
    if not solved_tasks:
        return None, algorithm_data

    # Define number of tasks to remove (e.g., 10-20% of solved tasks)
    num_to_remove = max(1, int(len(solved_tasks) * kwargs.get('removal_fraction', 0.15)))
    
    # 2. Define similarity weights
    phi = 9.0  # distance weight
    chi = 3.0  # time window weight
    psi = 2.0  # HP demand weight
    
    # Randomly select a seed task
    seed_task = random.choice(solved_tasks)
    removed_tasks = [seed_task]
    
    # 3. Relatedness function
    def get_relatedness(i, j):
        # Normalize distance
        dist_key = f"{i}_{j}"
        dist = problem_state['distance_matrix'].get(dist_key, problem_state['avg_intertask_dist'])
        norm_dist = dist / (problem_state['avg_intertask_dist'] + 1e-6)
        
        # Normalize time difference
        time_diff = abs(problem_state['task_time_window_lower'][i-1] - problem_state['task_time_window_lower'][j-1])
        norm_time = time_diff / (problem_state['planning_horizon'] + 1e-6)
        
        # Normalize HP demand difference
        hp_diff = abs(problem_state['task_min_horsepower'][i-1] - problem_state['task_min_horsepower'][j-1])
        norm_hp = hp_diff / (max(problem_state['task_min_horsepower']) + 1e-6)
        
        return phi * norm_dist + chi * norm_time + psi * norm_hp

    # 4. Iteratively find related tasks to remove
    while len(removed_tasks) < num_to_remove:
        # Pick a task already in the removed set to find neighbors for
        base_task = random.choice(removed_tasks)
        
        candidates = [t for t in solved_tasks if t not in removed_tasks]
        if not candidates:
            break
            
        # Sort by relatedness (lower is more related)
        candidates.sort(key=lambda x: get_relatedness(base_task, x))
        
        # Randomized selection (determinism vs randomness control)
        y = random.random()
        p = 3  # Determinism parameter
        idx = int(math.pow(y, p) * len(candidates))
        removed_tasks.append(candidates[idx])

    # 5. Execute removal via a "Reconstruct" logic or simply return a modified solution
    # Since the task requires returning an Operator, and we need a 'Removal' effect,
    # we create a new Solution object with these tasks filtered out.
    
    new_routes = []
    for route in current_sol.routes:
        new_routes.append([t for t in route if t not in removed_tasks])
        
    new_task_tugboats = {t: tugs for t, tugs in current_sol.task_tugboats.items() if t not in removed_tasks}
    new_task_start_times = {t: time for t, time in current_sol.task_start_times.items() if t not in removed_tasks}
    new_task_service_speeds = {t: spd for t, spd in current_sol.task_service_speeds.items() if t not in removed_tasks}
    
    # Filter transit speeds: only keep arcs where both nodes exist in the new route
    new_transit_speeds = {}
    for tug_id, route in enumerate(new_routes):
        # Depot to first task
        if route:
            first_task = route[0]
            key = (tug_id, -1, first_task)
            if key in current_sol.transit_speeds:
                new_transit_speeds[key] = current_sol.transit_speeds[key]
            
            # Between tasks
            for i in range(len(route) - 1):
                key = (tug_id, route[i], route[i+1])
                if key in current_sol.transit_speeds:
                    new_transit_speeds[key] = current_sol.transit_speeds[key]
                else:
                    new_transit_speeds[key] = 1 # Default to medium speed
            
            # Last task to depot
            last_task = route[-1]
            key = (tug_id, last_task, problem_state['num_tasks'])
            if key in current_sol.transit_speeds:
                new_transit_speeds[key] = current_sol.transit_speeds[key]

    from main import Solution # Assuming Solution is accessible
    
    updated_solution = Solution(
        routes=new_routes,
        task_tugboats=new_task_tugboats,
        task_start_times=new_task_start_times,
        task_service_speeds=new_task_service_speeds,
        transit_speeds=new_transit_speeds,
        num_tasks=problem_state['num_tasks']
    )

    # In this framework, we return the solution wrapped in an algorithm_data update 
    # or a dummy operator if the framework expects one. 
    # Since we must return an Operator, we return a "No-Op" or a specific Reset.
    # For compatibility with the 'Append/Insert' logic, we return None for the operator
    # but pass the modified solution through algorithm_data to be picked up.

    algorithm_data['last_ruin_tasks'] = removed_tasks
    algorithm_data['ruined_solution'] = updated_solution
    
    # To strictly follow the return signature while providing a 'removal' action:
    # We return the solution directly if the Hyper-Heuristic allows, 
    # or identify that this is a "Ruin" step.
    return None, algorithm_data
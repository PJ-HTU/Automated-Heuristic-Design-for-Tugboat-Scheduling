import random
import math

def spatial_ruin_and_recreate_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate strategy using spatial proximity for removal 
    and a bottleneck-aware matching logic for re-insertion.
    """
    from typing import List, Dict, Tuple
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    
    # --- RUIN PHASE: Spatial Proximity Removal ---
    # Determine how many tasks to ruin (e.g., 20% of solved tasks)
    solved_tasks = list(current_sol.task_tugboats.keys())
    if not solved_tasks:
        return None, algorithm_data
    
    num_to_ruin = max(1, int(len(solved_tasks) * 0.2))
    seed_task = random.choice(solved_tasks)
    
    # Calculate distances from seed task exit to other solved tasks' entrances
    distances = []
    for t in solved_tasks:
        if t == seed_task: continue
        key = f"{seed_task}_{t}"
        dist = dist_matrix.get(key, 999.0)
        distances.append((t, dist))
    
    # Sort by proximity and pick the nearest neighbors to ruin
    distances.sort(key=lambda x: x[1])
    tasks_to_remove = [seed_task] + [x[0] for x in distances[:num_to_ruin-1]]
    
    # Create a new solution state without the ruined tasks
    # (In a hyper-heuristic framework, we usually return an operator. 
    # Since we need to re-insert, we'll find a high-quality insertion for ONE of the removed tasks 
    # or a new unserved task to act as a 'recreate' step).
    
    # --- RECREATE PHASE: Bottleneck-First Insertion ---
    # We look for the most "constrained" task (either from ruined set or unserved set)
    all_unserved = [i for i in range(1, num_tasks + 1) if i not in current_sol.task_tugboats]
    candidates = list(set(tasks_to_remove) | set(all_unserved))
    
    if not candidates:
        return None, algorithm_data

    # Priority: Tasks with tightest time windows or highest HP demand (Bottleneck-first)
    candidates.sort(key=lambda x: (problem_state['task_time_window_upper'][x-1] - problem_state['task_time_window_lower'][x-1], 
                                   -problem_state['task_min_horsepower'][x-1]))
    
    target_task = candidates[0]
    target_idx = target_task - 1
    
    # Scoring Tugboats via "Bipartite Matching" logic: 
    # Minimize (Idle Time + HP Waste + Fuel Cost)
    best_op = None
    min_score = float('inf')
    
    for k in range(problem_state['num_tugboats']):
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k < problem_state['task_min_horsepower'][target_idx]:
            # Try to see if this tugboat + another could work (multi-tug logic)
            # For simplicity in a single operator return, we seek a single tugboat fit first
            if hp_k < problem_state['task_min_horsepower'][target_idx] * 0.4: # Too small
                continue

        # Calculate arrival time from last known position
        route = current_sol.routes[k]
        last_node = route[-1] if route else 0
        dist_key = f"{last_node}_{target_task}" if last_node != 0 else f"0_{target_task}"
        
        if dist_key not in dist_matrix: continue
        
        dist_to = dist_matrix[dist_key]
        
        # Try different speeds
        for v_to in range(3): # Transit speed
            speed_v = problem_state['speed_values'][v_to]
            travel_time = dist_to / speed_v
            
            # Earliest possible start
            ready_time = 0
            if route:
                # Need to calculate when the tugboat finished its last task
                prev_task = route[-1]
                prev_speed = current_sol.task_service_speeds[prev_task]
                prev_dist = problem_state['task_service_distance'][prev_task-1]
                prev_service_time = prev_dist / problem_state['speed_values'][prev_speed]
                ready_time = current_sol.task_start_times[prev_task] + prev_service_time
            
            arrival_time = ready_time + travel_time
            start_time = max(arrival_time, problem_state['task_time_window_lower'][target_idx])
            
            # Constraints
            if start_time <= problem_state['task_time_window_upper'][target_idx]:
                # Heuristic Score: Fuel + HP Slack + Time Slack
                hp_slack = hp_k - problem_state['task_min_horsepower'][target_idx]
                time_slack = start_time - arrival_time
                fuel_est = (problem_state['tugboat_beta'][k] * hp_k * (speed_v**2)) # Simplified proxy
                
                score = (fuel_est * 0.1) + (max(0, hp_slack) * 0.5) + (time_slack * 10.0)
                
                if score < min_score:
                    min_score = score
                    # Create the operator
                    from AppendTaskOperator import AppendTaskOperator
                    best_op = AppendTaskOperator(
                        tugboat_ids=k,
                        task_id=target_task,
                        start_time=start_time,
                        service_speed=1, # Default to medium
                        transit_speeds_to=v_to
                    )

    return best_op, algorithm_data
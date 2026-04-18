import math
import random

def ruin_and_recreate_bottleneck_b8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin and Recreate heuristic using Bottleneck Task Removal.
    Identifies tasks that are 'bottlenecks' (high fuel/time cost) and attempts to re-seat them.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    speed_values = problem_state['speed_values']
    
    # 1. Ruin Phase: Identify a bottleneck task to remove
    # If no tasks are scheduled, we skip Ruin and go to Recreate (Insertion)
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    if solved_tasks and random.random() < 0.8:
        # Calculate bottleneck scores: Fuel impact + Time Window Tightness
        bottleneck_task = -1
        max_score = -1.0
        
        for task_id in solved_tasks:
            # Score based on distance from previous nodes in assigned routes
            total_arrival_dist = 0
            tugs_assigned = current_sol.task_tugboats[task_id]
            for k in tugs_assigned:
                route = current_sol.routes[k]
                idx = route.index(task_id)
                prev_node = route[idx-1] if idx > 0 else -1 # -1 represents depot 0
                key = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
                total_arrival_dist += dist_matrix.get(key, 0)
            
            # Combine distance with time window pressure
            tw_width = problem_state['task_time_window_upper'][task_id-1] - problem_state['task_time_window_lower'][task_id-1]
            score = total_arrival_dist / (tw_width + 0.1)
            
            if score > max_score:
                max_score = score
                bottleneck_task = task_id
        
        # To simulate a 'Ruin' operator in this framework, we identify an unexecuted task 
        # or the bottleneck and try to perform a high-quality insertion.
        target_task = bottleneck_task
    else:
        # Recreate Phase: Pick a random unexecuted task
        unexecuted = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
        if not unexecuted:
            return None, algorithm_data
        target_task = random.choice(unexecuted)

    # 2. Recreate Phase: Find best insertion for target_task
    best_op = None
    min_insertion_cost = float('inf')
    
    # Try different tugboats that can satisfy HP requirements
    required_hp = problem_state['task_min_horsepower'][target_task-1]
    max_tugs_allowed = problem_state['task_max_tugs'][target_task-1]
    
    # Simple check for single or dual tugboat assignment
    potential_tugs = []
    for k in range(num_tugs):
        if problem_state['tugboat_horsepower'][k] >= required_hp:
            potential_tugs.append([k])
            
    # Also try pairs if needed
    if len(potential_tugs) == 0:
        for k1 in range(num_tugs):
            for k2 in range(k1 + 1, num_tugs):
                if problem_state['tugboat_horsepower'][k1] + problem_state['tugboat_horsepower'][k2] >= required_hp:
                    potential_tugs.append([k1, k2])
                    if len(potential_tugs) > 10: break # Limit search
    
    # Evaluate Append/Insert for selected tug sets
    for tug_set in potential_tugs[:5]: # Heuristic limiting
        if len(tug_set) > max_tugs_allowed: continue
        
        for s_speed in [0, 1, 2]: # Service speed levels
            # CalculateEarliest possible start time across the selected tugboats
            earliest_start = problem_state['task_time_window_lower'][target_task-1]
            valid_set = True
            t_speeds_to = []
            
            for k in tug_set:
                route = current_sol.routes[k]
                last_node = route[-1] if route else -1
                dist_key = f"0_{target_task}" if last_node == -1 else f"{last_node}_{target_task}"
                dist = dist_matrix.get(dist_key, 0)
                
                # Assume medium transit speed (1) for feasibility check
                travel_time = dist / speed_values[1]
                arrival_time = 0 # If route empty, starts at 0
                if last_node != -1:
                    prev_finish = current_sol.task_start_times[last_node] + (problem_state['task_service_distance'][last_node-1] / speed_values[current_sol.task_service_speeds[last_node]])
                    arrival_time = prev_finish + travel_time
                
                earliest_start = max(earliest_start, arrival_time)
                t_speeds_to.append(1)

            if earliest_start <= problem_state['task_time_window_upper'][target_task-1]:
                # Heuristic cost: fuel based on distance
                cost = (earliest_start * 10) # Proxy for fuel and time
                if cost < min_insertion_cost:
                    min_insertion_cost = cost
                    from AppendTaskOperator import AppendTaskOperator
                    best_op = AppendTaskOperator(
                        tugboat_ids=tug_set,
                        task_id=target_task,
                        start_time=earliest_start,
                        service_speed=s_speed,
                        transit_speeds_to=t_speeds_to
                    )

    return best_op, algorithm_data
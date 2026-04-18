import math
import random

def geographic_savings_merging_h3k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Savings-based Merging heuristic combined with geographical proximity 
    and local speed optimization.
    """
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    hp_tugs = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    dist_service = problem_state['task_service_distance']
    speed_vals = problem_state['speed_values']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Calculate Savings Matrix (Geographical Proximity)
    # Savings S_ij = d(0, i_ent) + d(j_exit, depot) - d(i_exit, j_ent)
    savings = []
    for i in unsolved_tasks:
        for j in unsolved_tasks:
            if i == j: continue
            d_0_i = dist_matrix.get(f'0_{i}', 1000.0)
            d_j_depot = dist_matrix.get(f'{j}_{num_tasks+1}', 1000.0)
            d_i_j = dist_matrix.get(f'{i}_{j}', 1000.0)
            s_val = d_0_i + d_j_depot - d_i_j
            savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 4. Attempt to Build a Multi-Tug Assignment for the best pair or single task
    # To keep it simple and robust for a single operator call, 
    # we pick the highest saving pair and try to append them to available tugboats.
    
    target_task = None
    selected_tugs = []
    
    # Pick the first task from savings or just the first unsolved
    if savings:
        target_task = savings[0][1]
    else:
        target_task = unsolved_tasks[0]

    # Find tugboats that can fulfill the HP requirement
    needed_hp = task_min_hp[target_task - 1]
    max_tugs_allowed = task_max_tugs[target_task - 1]
    
    # Sort tugboats by available time (approximate)
    tug_availability = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        if not route:
            end_time = 0.0
            last_node = -1 # Depot 0
        else:
            last_node = route[-1]
            end_time = current_sol.task_start_times[last_node] + (dist_service[last_node-1] / speed_vals[current_sol.task_service_speeds[last_node]])
            # Add transit to depot to be safe, but here we just need current end
        tug_availability.append((end_time, k, last_node))
    
    tug_availability.sort(key=lambda x: x[0])

    # Greedy Selection of Tugboats for the task
    current_hp = 0.0
    for end_time, k, last_node in tug_availability:
        if len(selected_tugs) < max_tugs_allowed:
            selected_tugs.append(k)
            current_hp += hp_tugs[k]
            if current_hp >= needed_hp:
                break
                
    if current_hp < needed_hp:
        return None, algorithm_data

    # 5. Determine Timing and Speed (Medium speed default for balance)
    service_speed = 1 
    transit_speed = 1
    
    # Calculate earliest start based on all participating tugboats
    earliest_possible = tw_lower[target_task - 1]
    for k in selected_tugs:
        route = current_sol.routes[k]
        if not route:
            prev_node_key = f'0_{target_task}'
            travel_time = dist_matrix.get(prev_node_key, 0) / speed_vals[transit_speed]
            earliest_possible = max(earliest_possible, travel_time)
        else:
            prev_task = route[-1]
            # Time when prev task ends
            prev_end = current_sol.task_start_times[prev_task] + (dist_service[prev_task-1] / speed_vals[current_sol.task_service_speeds[prev_task]])
            travel_time = dist_matrix.get(f'{prev_task}_{target_task}', 0) / speed_vals[transit_speed]
            earliest_possible = max(earliest_possible, prev_end + travel_time)

    # Check validity against time window upper bound
    if earliest_possible > tw_upper[target_task - 1]:
        # Try fast transit speed
        transit_speed = 2
        earliest_possible = tw_lower[target_task - 1]
        for k in selected_tugs:
            route = current_sol.routes[k]
            prev_node = route[-1] if route else 0
            key = f'0_{target_task}' if prev_node == 0 else f'{prev_node}_{target_task}'
            travel = dist_matrix.get(key, 0) / speed_vals[2]
            prev_finish = (current_sol.task_start_times[prev_node] + (dist_service[prev_node-1] / speed_vals[current_sol.task_service_speeds[prev_node]])) if prev_node > 0 else 0
            earliest_possible = max(earliest_possible, prev_finish + travel)
            
        if earliest_possible > tw_upper[target_task - 1]:
            return None, algorithm_data

    # 6. Create Operator
    from AppendTaskOperator import AppendTaskOperator
    
    # Determine transit speeds to and from (return to depot)
    # Using the calculated transit_speed
    op = AppendTaskOperator(
        tugboat_ids=selected_tugs,
        task_id=target_task,
        start_time=earliest_possible,
        service_speed=service_speed,
        transit_speeds_to=transit_speed,
        transit_speeds_from=1 # Default medium for return
    )
    
    return op, algorithm_data
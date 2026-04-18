import random
import math

def ruin_and_recreate_b9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate strategy.
    1. Ruin: Randomly removes a subset of tasks from the current solution.
    2. Recreate: Re-inserts unassigned tasks using a logic based on temporal and fuel savings.
    """
    # 1. Extract environment data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    speeds = problem_state['speed_values']
    current_sol = problem_state['current_solution']
    
    # Initialize algorithm data if not present
    if 'ruin_fraction' not in algorithm_data:
        algorithm_data['ruin_fraction'] = 0.3
    
    # 2. Identify currently solved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    # 3. Ruin Phase: Choose tasks to remove
    if not solved_tasks:
        # If no tasks solved, try to insert a random unassigned task
        unassigned = [i for i in range(1, num_tasks + 1)]
        target_task = random.choice(unassigned)
    else:
        num_to_remove = max(1, int(len(solved_tasks) * algorithm_data['ruin_fraction']))
        removed = random.sample(solved_tasks, num_to_remove)
        # In this specific architecture, we return an Operator. 
        # Since we want to 'recreate', we look for a task not in the 'ruined' solution 
        # or one of the tasks we just 'removed' to re-insert elsewhere.
        target_task = random.choice(removed)

    # 4. Recreate Phase: Find a valid insertion for target_task
    # We look for the best tugboat(s) and position based on "Savings"
    best_op = None
    min_cost_impact = float('inf')
    
    # Task requirements
    min_hp = problem_state['task_min_horsepower'][target_task - 1]
    max_tugs_allowed = problem_state['task_max_tugs'][target_task - 1]
    tw_a = problem_state['task_time_window_lower'][target_task - 1]
    tw_b = problem_state['task_time_window_upper'][target_task - 1]
    service_dist = problem_state['task_service_distance'][target_task - 1]

    # Try different service speeds (0: slow, 1: med, 2: fast)
    for s_speed_idx in range(len(speeds)):
        service_time = service_dist / speeds[s_speed_idx]
        
        # Simple tugboat selection: Find smallest set of tugs that meet HP requirement
        available_tugs = []
        for k in range(num_tugs):
            # Check if tugboat has capacity (heuristic check)
            available_tugs.append((k, problem_state['tugboat_horsepower'][k]))
        
        # Sort by HP descending to meet requirement with fewer tugs
        available_tugs.sort(key=lambda x: x[1], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        for k_id, hp in available_tugs:
            selected_tugs.append(k_id)
            current_hp += hp
            if current_hp >= min_hp or len(selected_tugs) >= max_tugs_allowed:
                break
        
        if current_hp < min_hp:
            continue

        # For the selected tugs, find the best insertion position
        # We simplify by checking the 'Append' position for each route
        possible_start_time = tw_a
        transit_speeds_to = []
        valid_for_all = True
        
        for k_id in selected_tugs:
            route = current_sol.routes[k_id]
            prev_node = route[-1] if route else 0
            d_key = f"{prev_node}_{target_task}" if prev_node != 0 else f"0_{target_task}"
            dist_to = dist_matrix.get(d_key, 100.0)
            
            # Find fastest transit speed to ensure we hit the time window
            transit_speed_idx = 2 
            arrival_at_task = 0.0
            if prev_node != 0:
                # If not coming from depot, we need the end time of the previous task
                prev_task_end = current_sol.task_start_times[prev_node] + (problem_state['task_service_distance'][prev_node-1] / speeds[current_sol.task_service_speeds[prev_node]])
                arrival_at_task = prev_task_end + (dist_to / speeds[transit_speed_idx])
            else:
                arrival_at_task = dist_to / speeds[transit_speed_idx]
            
            possible_start_time = max(possible_start_time, arrival_at_task)
            transit_speeds_to.append(transit_speed_idx)

        # Final validity check
        if possible_start_time <= tw_b and (possible_start_time + service_time) <= problem_state['planning_horizon']:
            # Calculate a heuristic cost (Fuel estimate)
            fuel_est = sum(problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * (speeds[s_speed_idx]**2) for k in selected_tugs)
            
            if fuel_est < min_cost_impact:
                min_cost_impact = fuel_est
                from AppendTaskOperator import AppendTaskOperator # Imported inside as per some hyper-heuristic patterns
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task,
                    start_time=possible_start_time,
                    service_speed=s_speed_idx,
                    transit_speeds_to=transit_speeds_to
                )

    # Return the selected operator or a default if none found
    if best_op is None:
        # Fallback: try to add any unassigned task with basic settings
        unassigned = [i for i in range(1, num_tasks + 1) if i not in current_sol.task_tugboats]
        if unassigned:
            # Simple Append for the first unassigned task to the first tugboat
            from AppendTaskOperator import AppendTaskOperator
            best_op = AppendTaskOperator(
                tugboat_ids=[0],
                task_id=unassigned[0],
                start_time=problem_state['task_time_window_lower'][unassigned[0]-1],
                service_speed=1,
                transit_speeds_to=[1]
            )
    
    return best_op, algorithm_data
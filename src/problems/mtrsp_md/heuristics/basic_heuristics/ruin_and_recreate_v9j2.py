import random
import math

def ruin_and_recreate_v9j2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin and Recreate strategy to escape local optima.
    1. Ruin: Identifies and removes tasks based on high fuel cost or long wait times.
    2. Recreate: Re-inserts tasks using a greedy-randomized logic to explore new configurations.
    """
    # 1. Initialization and Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    
    # Track uncompleted tasks
    completed_tasks = list(current_sol.task_tugboats.keys())
    all_tasks = set(range(1, num_tasks + 1))
    uncompleted_tasks = list(all_tasks - set(completed_tasks))
    
    # 2. Ruin Phase: If we have completed tasks, remove some to allow reconfiguration
    # We remove 20% to 40% of completed tasks (minimum 1 if any exist)
    if completed_tasks:
        ruin_fraction = random.uniform(0.2, 0.4)
        num_to_remove = max(1, int(len(completed_tasks) * ruin_fraction))
        
        # Calculate "badness" for each task to prioritize removal
        # (High fuel for tugboats or high idle time before task)
        task_costs = []
        for task_id in completed_tasks:
            cost = 0
            tugs = current_sol.task_tugboats.get(task_id, [])
            for t_id in tugs:
                # Approximate service fuel
                cost += problem_state['tugboat_alpha'][t_id] * problem_state['tugboat_horsepower'][t_id] * problem_state['task_service_time'][task_id-1]
            task_costs.append((task_id, cost))
        
        # Sort by cost descending and remove the "worst" ones
        task_costs.sort(key=lambda x: x[1], reverse=True)
        to_remove = [x[0] for x in task_costs[:num_to_remove]]
        
        # Build a "ruined" solution
        new_routes = []
        for route in current_sol.routes:
            new_routes.append([t for t in route if t not in to_remove])
        
        new_task_tugboats = {tid: tugs for tid, tugs in current_sol.task_tugboats.items() if tid not in to_remove}
        new_task_start_times = {tid: st for tid, st in current_sol.task_start_times.items() if tid not in to_remove}
        
        ruined_sol = current_sol.__class__(
            routes=new_routes,
            task_tugboats=new_task_tugboats,
            task_start_times=new_task_start_times,
            tugboat_base_assignment=current_sol.tugboat_base_assignment,
            num_tasks=num_tasks,
            num_bases=problem_state['num_bases']
        )
        
        # Update uncompleted pool
        uncompleted_tasks.extend(to_remove)
    else:
        ruined_sol = current_sol

    # 3. Recreate Phase: Attempt to insert uncompleted tasks
    if not uncompleted_tasks:
        return None, algorithm_data

    # Randomly pick an uncompleted task
    random.shuffle(uncompleted_tasks)
    target_task = uncompleted_tasks[0]
    
    # Search for feasible insertion across all tugboats
    # We look for tugboats that can meet the horsepower and time window
    best_op = None
    min_extra_fuel = float('inf')
    
    # Task specific requirements
    min_hp = problem_state['task_min_horsepower'][target_task-1]
    max_tugs = problem_state['task_max_tugs'][target_task-1]
    t_start_min = problem_state['task_time_window_lower'][target_task-1]
    t_start_max = problem_state['task_time_window_upper'][target_task-1]
    duration = problem_state['task_service_time'][target_task-1]

    # Simple logic: Try to find a set of tugboats (up to max_tugs) to perform the task
    # For speed in this heuristic, we check current end of routes
    candidate_tugs = []
    for k in range(num_tugboats):
        route = ruined_sol.routes[k]
        base_id = ruined_sol.tugboat_base_assignment[k]
        
        # Determine current location and time
        if not route:
            curr_loc = str(base_id)
            curr_time = 0.0
        else:
            last_task = route[-1]
            curr_loc = str(last_task)
            curr_time = ruined_sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
        
        # Travel to target task entrance
        travel_key = f"{curr_loc}_{target_task}"
        if travel_key in time_matrix:
            arrival_time = curr_time + time_matrix[travel_key]
            if arrival_time <= t_start_max:
                start_time = max(arrival_time, t_start_min)
                # Check return to base feasibility (coarse check)
                return_key = f"{target_task}_{num_tasks + abs(base_id)}"
                if return_key in time_matrix:
                    if start_time + duration + time_matrix[return_key] <= problem_state['planning_horizon']:
                        candidate_tugs.append((k, start_time, problem_state['tugboat_horsepower'][k]))

    # If we have enough HP, build the Append Operator
    candidate_tugs.sort(key=lambda x: x[2], reverse=True) # Use highest HP first
    selected_tugs = []
    accumulated_hp = 0
    latest_arrival = 0
    
    for t_id, arr, hp in candidate_tugs:
        selected_tugs.append(t_id)
        accumulated_hp += hp
        latest_arrival = max(latest_arrival, arr)
        if accumulated_hp >= min_hp and len(selected_tugs) <= max_tugs:
            # Found a valid coalition
            from .operators import AppendTaskOperator
            best_op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=target_task, start_time=latest_arrival)
            break
        if len(selected_tugs) >= max_tugs:
            break

    # If no append possible, return current or ruined solution to let hyper-heuristic try another
    if best_op:
        return best_op, algorithm_data
    else:
        # In ruin-and-recreate, if we can't recreate, we effectively just perturbed the solution
        # But we must return an operator. If nothing found, return None.
        return None, algorithm_data
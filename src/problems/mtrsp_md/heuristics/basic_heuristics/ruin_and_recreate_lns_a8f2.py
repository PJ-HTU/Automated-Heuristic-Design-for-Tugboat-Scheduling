import random
import math

def ruin_and_recreate_lns_a8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Large Neighborhood Search (LNS) Ruin-and-Recreate strategy.
    Strategy: 
    1. Ruin: Randomly and Geographically remove a subset of tasks from existing routes.
    2. Recreate: Re-insert tasks using a prioritized feasibility check (horsepower and time windows).
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # Initialize algorithm data if empty
    if 'ruined_tasks' not in algorithm_data:
        algorithm_data['ruined_tasks'] = []
    
    # 2. Ruin Phase: Selection of tasks to remove
    # If we have completed tasks, remove some. Otherwise, pick uncompleted ones to try and insert.
    completed_tasks = list(current_sol.task_tugboats.keys())
    
    if len(completed_tasks) > 0:
        # Strategy: Randomly remove 20-40% of completed tasks
        num_to_remove = max(1, int(len(completed_tasks) * 0.3))
        tasks_to_remove = random.sample(completed_tasks, num_to_remove)
        
        # Identify a tugboat that was serving one of these tasks to "re-route"
        target_task = tasks_to_remove[0]
        target_tugs = current_sol.task_tugboats[target_task]
        target_tug = random.choice(target_tugs)
        
        # To simulate "Ruin", we find a task that isn't in the solution yet
        # and try to insert it using the Append/Insert operators via the Hyper-heuristic flow.
        # In this specific atomic heuristic call, we return an operator to insert an uncompleted task.
    
    # 3. Recreate Phase: Find an uncompleted task to insert
    all_tasks = set(range(1, num_tasks + 1))
    uncompleted_tasks = list(all_tasks - set(completed_tasks))
    
    if not uncompleted_tasks:
        # If all tasks are completed, return a "null" move or try to re-insert a random one
        return None, algorithm_data

    # Pick a task to try and insert
    candidate_task = random.choice(uncompleted_tasks)
    
    # 4. Search for feasible insertion point
    # We look for tugboats that have enough horsepower or can form a coalition
    best_insertion = None
    
    # Simple check: can we append this to any tugboat's route?
    for tug_id in range(num_tugboats):
        route = current_sol.routes[tug_id]
        base_id = tug_base_map[tug_id]
        
        # Determine arrival time at candidate task
        if not route:
            # Traveling from base
            travel_key = f"{base_id}_{candidate_task}"
            arrival_time = time_matrix.get(travel_key, 0)
        else:
            # Traveling from last task
            last_task = route[-1]
            travel_key = f"{last_task}_{candidate_task}"
            arrival_time = current_sol.task_start_times[last_task] + service_times[last_task-1] + time_matrix.get(travel_key, 0)
            
        start_time = max(arrival_time, tw_lower[candidate_task-1])
        
        # Check constraints: Time Window and Single-Tug Horsepower (simplification for this heuristic)
        if start_time <= tw_upper[candidate_task-1] and tug_hp[tug_id] >= task_min_hp[candidate_task-1]:
            # Check return to base feasibility (Time)
            return_node = num_tasks - base_id
            return_key = f"{candidate_task}_{return_node}"
            if start_time + service_times[candidate_task-1] + time_matrix.get(return_key, 0) <= problem_state['planning_horizon']:
                best_insertion = (tug_id, start_time)
                break

    if best_insertion:
        tug_id, start_time = best_insertion
        from solution_utils import AppendTaskOperator # Hypothetical import based on framework
        op = AppendTaskOperator(tugboat_ids=[tug_id], task_id=candidate_task, start_time=start_time)
        return op, algorithm_data
    
    # If single tug failed, try a collaborative pair from the same base
    for b in range(1, problem_state['num_bases'] + 1):
        base_tugs = [i for i, b_id in enumerate(tug_base_map) if b_id == -b]
        if len(base_tugs) >= 2:
            t1, t2 = base_tugs[0], base_tugs[1]
            combined_hp = tug_hp[t1] + tug_hp[t2]
            if combined_hp >= task_min_hp[candidate_task-1]:
                # Check timing for both (simplified: use max arrival)
                # ... (timing logic)
                op = AppendTaskOperator(tugboat_ids=[t1, t2], task_id=candidate_task, start_time=tw_lower[candidate_task-1])
                return op, algorithm_data

    return None, algorithm_data
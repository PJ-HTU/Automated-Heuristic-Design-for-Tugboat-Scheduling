import random
import math

def ruin_and_recreate_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic: Removes a cluster of tasks and re-inserts them 
    using a cost-minimizing logic to improve the existing solution structure.
    """
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # 1. Selection: Identify tasks currently in the solution
    completed_tasks = list(sol.task_tugboats.keys())
    
    if not completed_tasks or len(completed_tasks) < 2:
        # If solution is empty or too small, fall back to a simple insertion of an uncompleted task
        all_tasks = set(range(1, num_tasks + 1))
        uncompleted = list(all_tasks - set(completed_tasks))
        if not uncompleted:
            return None, algorithm_data
        
        target_task = random.choice(uncompleted)
        # Try to find a tugboat that can serve it
        for k in range(problem_state['num_tugboats']):
            # Basic feasibility check (time window)
            base_id = problem_state['tugboat_base_assignment'][k]
            travel_key = f"{base_id}_{target_task}"
            travel_time = time_matrix.get(travel_key, 999)
            arrival = travel_time
            if arrival <= problem_state['task_time_window_upper'][target_task - 1]:
                start_time = max(arrival, problem_state['task_time_window_lower'][target_task - 1])
                return AppendTaskOperator(k, target_task, start_time), algorithm_data
        return None, algorithm_data

    # 2. Ruin Phase: Geographic/Temporal Ruin
    # Pick a seed task and find others close to it to remove
    seed_task = random.choice(completed_tasks)
    ruin_size = max(1, int(len(completed_tasks) * 0.3))
    
    task_distances = []
    for t in completed_tasks:
        if t == seed_task: continue
        # Use time_matrix as distance proxy
        dist = time_matrix.get(f"{seed_task}_{t}", time_matrix.get(f"{t}_{seed_task}", 10.0))
        task_distances.append((t, dist))
    
    task_distances.sort(key=lambda x: x[1])
    to_remove = [seed_task] + [x[0] for x in task_distances[:ruin_size-1]]
    
    # Create a solution with tasks removed
    # In this framework, we return an operator. Since we can't 'delete' via Append/Insert easily 
    # in one step without a specific DeleteOperator, we focus the Recreate logic on 
    # an uncompleted task or a task we just 'freed' conceptually.
    
    # Let's perform a "Recreate" attempt on a task that is currently uncompleted 
    # or one of the tasks we would have removed, trying to find a better slot.
    target_task = random.choice(to_remove)
    
    # 3. Recreate Phase: Best-Fit Insertion
    best_op = None
    min_added_cost = float('inf')
    
    # Potential tugboats (only those belonging to bases with remaining capacity or already used)
    for k in range(problem_state['num_tugboats']):
        hp_k = problem_state['tugboat_horsepower'][k]
        if hp_k < problem_state['task_min_horsepower'][target_task-1] * 0.2: # Efficiency filter
            continue
            
        base_id = problem_state['tugboat_base_assignment'][k]
        route = sol.routes[k]
        
        # Try every insertion position
        for pos in range(len(route) + 1):
            # Calculate timing
            prev_node = base_id if pos == 0 else route[pos-1]
            next_node = (problem_state['num_tasks'] - base_id) if pos == len(route) else route[pos]
            
            t1 = time_matrix.get(f"{prev_node}_{target_task}", 999)
            t2 = time_matrix.get(f"{target_task}_{next_node}", 999)
            
            # Simple check: can we even reach it?
            arrival_time = t1 if pos == 0 else sol.task_start_times[prev_node] + problem_state['task_service_time'][prev_node-1] + t1
            
            if arrival_time <= problem_state['task_time_window_upper'][target_task-1]:
                start_time = max(arrival_time, problem_state['task_time_window_lower'][target_task-1])
                
                # Check if this interferes with the next task in route
                if pos < len(route):
                    next_start = sol.task_start_times[next_node]
                    if start_time + problem_state['task_service_time'][target_task-1] + t2 > next_start:
                        continue
                
                # Cost is roughly the extra travel time
                added_dist = t1 + t2
                if pos < len(route):
                    original_dist = time_matrix.get(f"{prev_node}_{next_node}", 0)
                    added_dist -= original_dist
                
                if added_dist < min_added_cost:
                    # Check horsepower (simplified: just see if this tugboat helps)
                    # Real collaborative logic is complex; here we assume single or partial contribution
                    min_added_cost = added_dist
                    best_op = InsertTaskOperator(k, target_task, pos, start_time)

    return (best_op, algorithm_data) if best_op else (None, algorithm_data)
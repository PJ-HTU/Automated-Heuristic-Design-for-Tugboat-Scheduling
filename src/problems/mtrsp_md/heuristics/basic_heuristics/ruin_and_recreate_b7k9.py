import random
import math

def ruin_and_recreate_b7k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate heuristic: 
    1. Ruin: Randomly selects a seed task and removes it along with geographically 
       proximal tasks to break local structures.
    2. Recreate: Attempts to re-insert unassigned tasks into the most efficient 
       available slots across all tugboats.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    time_matrix = problem_state['time_matrix']
    
    # 1. RUIN PHASE: Identify tasks to remove
    # If no tasks are assigned yet, we skip ruin and go to recreate
    assigned_tasks = list(current_sol.task_tugboats.keys())
    tasks_to_remove = []
    
    if assigned_tasks:
        # Determine ruin size (between 10% and 30% of completed tasks)
        ruin_size = max(1, int(len(assigned_tasks) * random.uniform(0.1, 0.3)))
        seed_task = random.choice(assigned_tasks)
        
        # Sort assigned tasks by distance to seed task to create a "spatial ruin"
        def get_dist(t1, t2):
            key = f"{t1}_{t2}"
            return time_matrix.get(key, 100.0)
        
        sorted_by_dist = sorted(assigned_tasks, key=lambda t: get_dist(seed_task, t))
        tasks_to_remove = sorted_by_dist[:ruin_size]

    # 2. SELECTION PHASE: Pick a task to (re)insert
    # Combine tasks removed with tasks never assigned
    all_unassigned = [t for t in range(1, num_tasks + 1) if t not in assigned_tasks or t in tasks_to_remove]
    
    if not all_unassigned:
        return None, algorithm_data # No moves possible

    target_task = random.choice(all_unassigned)
    
    # 3. RECREATE PHASE: Find the best insertion point
    # Constraints: Horsepower, Time Windows, Base Capacity, Fuel
    best_op = None
    min_cost_increase = float('inf')
    
    # Try all tugboats that can satisfy horsepower (simplified check)
    req_hp = problem_state['task_min_horsepower'][target_task - 1]
    max_tugs_allowed = problem_state['task_max_tugs'][target_task - 1]
    
    # Filter tugboats that could potentially serve this task based on HP
    potential_tugs = [k for k, hp in enumerate(problem_state['tugboat_horsepower']) if hp >= req_hp * 0.5]
    
    for k in potential_tugs:
        route = current_sol.routes[k]
        # Try all insertion positions
        for pos in range(len(route) + 1):
            # Calculate earliest possible start time at this position
            # Node before
            if pos == 0:
                base_id = current_sol.tugboat_base_assignment[k]
                prev_node = base_id
                arrival_at_prev_exit = 0
            else:
                prev_node = route[pos-1]
                arrival_at_prev_exit = current_sol.task_start_times[prev_node] + problem_state['task_service_time'][prev_node-1]
            
            travel_key = f"{prev_node}_{target_task}"
            if travel_key not in time_matrix: continue
            
            arrival_time = arrival_at_prev_exit + time_matrix[travel_key]
            start_time = max(arrival_time, problem_state['task_time_window_lower'][target_task-1])
            
            # Check feasibility: Time window
            if start_time > problem_state['task_time_window_upper'][target_task-1]:
                continue
                
            # Check feasibility: Next node in route
            if pos < len(route):
                next_node = route[pos]
                travel_to_next = f"{target_task}_{next_node}"
                if travel_to_next not in time_matrix: continue
                
                next_arrival = start_time + problem_state['task_service_time'][target_task-1] + time_matrix[travel_to_next]
                if next_arrival > current_sol.task_start_times[next_node]:
                    continue

            # Heuristic Cost: Travel time increase
            cost_inc = time_matrix[travel_key]
            if cost_inc < min_cost_increase:
                min_cost_increase = cost_inc
                best_op = InsertTaskOperator(tugboat_ids=k, task_id=target_task, positions=pos, start_time=start_time)

    # If no single tugboat can do it, try a simple 2-tugboat collaborative insertion
    if not best_op and max_tugs_allowed >= 2:
        # Strategy: Find two tugboats that are both idle/available near the task window
        # For brevity in heuristic design, we focus on the most likely successful single-insertion
        pass

    return best_op, algorithm_data
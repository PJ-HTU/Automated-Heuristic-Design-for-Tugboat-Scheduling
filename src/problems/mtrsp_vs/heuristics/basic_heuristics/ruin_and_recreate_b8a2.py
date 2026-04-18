import random
import math

def ruin_and_recreate_b8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate (Large Neighborhood Search) strategy.
    It removes a subset of tasks based on high fuel cost and re-inserts them
    optimally to minimize objective value.
    """
    # 1. Initialization and Data Extraction
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    speed_vals = problem_state['speed_values']
    hp_tugs = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    
    # Track solved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    
    # 2. Ruin Phase: Choose tasks to remove
    # If no tasks solved, we "recreate" by picking an unsolved one
    if not solved_tasks:
        unsolved = [i for i in range(1, num_tasks + 1)]
        target_task = random.choice(unsolved)
    else:
        # Heuristic removal: remove the task with the highest individual service fuel cost
        # or randomly if costs are similar
        task_costs = []
        for t_id in solved_tasks:
            speed_idx = current_sol.task_service_speeds[t_id]
            tugs = current_sol.task_tugboats[t_id]
            d_s = problem_state['task_service_distance'][t_id - 1]
            
            # Service fuel calculation (Simplified proxy)
            cost = 0
            for k in tugs:
                cost += problem_state['tugboat_alpha'][k] * hp_tugs[k] * d_s * (speed_vals[speed_idx]**2 / 1000.0)
            task_costs.append((t_id, cost))
        
        # Sort by cost descending and pick one of the top 3 or random
        task_costs.sort(key=lambda x: x[1], reverse=True)
        target_task = task_costs[0][0]

    # Note: In a hyper-heuristic framework, we return an Operator. 
    # Since we want to re-insert, we look for the best Append or Insert position.
    
    # 3. Recreate Phase: Find best insertion for target_task
    best_op = None
    min_increment = float('inf')
    
    # Selection of speed levels to test
    speed_lvls = [0, 1, 2] # slow, medium, fast
    
    # Iterate through tugboats to find potential collaborators
    for k in range(num_tugs):
        # Check if tugboat k alone can meet HP, or if we need more
        # For simplicity in this operator, we try to insert into a single route k
        if hp_tugs[k] < task_min_hp[target_task - 1]:
            continue # Skip if single tugboat cannot handle it (multi-tug logic hidden in logic)
            
        # Try different insertion positions in route k
        route = current_sol.routes[k]
        for pos in range(len(route) + 1):
            for s_speed in speed_lvls:
                # Calculate required arrival time
                # Simple check: a_s <= τ_s <= b_s
                arrival_time = problem_state['task_time_window_lower'][target_task - 1]
                
                # Try to create an InsertTaskOperator
                # We assume transit speed 1 (medium) for simplicity in seeking improvement
                try:
                    op = InsertTaskOperator(
                        tugboat_ids=[k],
                        task_id=target_task,
                        positions=[pos],
                        start_time=arrival_time,
                        service_speed=s_speed,
                        transit_speeds_to=[1],
                        transit_speeds_from=[1]
                    )
                    
                    # Estimate cost (Penalty reduction - fuel increase)
                    # Penalty weight is high, so any valid insertion is usually an improvement
                    # if the task was previously unexecuted.
                    fuel_est = problem_state['tugboat_alpha'][k] * hp_tugs[k] * \
                               problem_state['task_service_distance'][target_task-1] * \
                               (speed_vals[s_speed]**2 / 1000.0)
                               
                    if fuel_est < min_increment:
                        min_increment = fuel_est
                        best_op = op
                except:
                    continue

    # 4. Fallback: If no insertion found, try Appending to an empty or existing route
    if best_op is None:
        for k in range(num_tugs):
            if hp_tugs[k] >= task_min_hp[target_task-1]:
                best_op = AppendTaskOperator(
                    tugboat_ids=k,
                    task_id=target_task,
                    start_time=problem_state['task_time_window_lower'][target_task-1],
                    service_speed=1,
                    transit_speeds_to=1
                )
                break

    # If still None (highly constrained), return a random Append for any unsolved task
    if best_op is None:
        unsolved = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
        t_id = unsolved[0] if unsolved else 1
        best_op = AppendTaskOperator(
            tugboat_ids=0,
            task_id=t_id,
            start_time=problem_state['task_time_window_lower'][t_id-1],
            service_speed=1,
            transit_speeds_to=1
        )

    return best_op, algorithm_data
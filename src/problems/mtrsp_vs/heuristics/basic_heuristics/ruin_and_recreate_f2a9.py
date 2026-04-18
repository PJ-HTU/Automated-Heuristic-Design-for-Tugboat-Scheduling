import random
import math

def ruin_and_recreate_f2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Ruin-and-Recreate heuristic focusing on Shaw Removal (relatedness) 
    and random re-insertion to diversify the search space.
    """
    # 1. Initialization and Data Extraction
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    dist_matrix = problem_state['distance_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_hp_req = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    
    # Track solved tasks
    solved_tasks = list(sol.task_tugboats.keys())
    
    # If no tasks are solved, try a basic greedy insertion to start
    if not solved_tasks:
        # Fallback: Pick a random task and try to assign to the strongest tugboat
        t_id = random.randint(1, num_tasks)
        best_tug = max(range(num_tugs), key=lambda k: tug_hp[k])
        if tug_hp[best_tug] >= task_hp_req[t_id-1]:
            op = AppendTaskOperator(
                tugboat_ids=[best_tug],
                task_id=t_id,
                start_time=task_tw_lower[t_id-1],
                service_speed=1, # Medium
                transit_speeds_to=1
            )
            return op, algorithm_data
        return None, algorithm_data

    # 2. RUIN PHASE: Shaw Removal Logic
    # Select a seed task to remove
    seed_task = random.choice(solved_tasks)
    
    # Calculate relatedness to seed task (Distance + Time Window similarity)
    def get_relatedness(t1, t2):
        # Distance between exit of t1 and entrance of t2
        d_key = f"{t1}_{t2}"
        dist = dist_matrix.get(d_key, 50.0) 
        time_diff = abs(task_tw_lower[t1-1] - task_tw_lower[t2-1])
        return dist + 2.0 * time_diff # Weight time window proximity

    # Sort solved tasks by relatedness and remove top N (e.g., 20% of solved tasks)
    solved_tasks.sort(key=lambda t: get_relatedness(seed_task, t))
    ruin_count = max(1, int(len(solved_tasks) * 0.3))
    tasks_to_reinsert = solved_tasks[:ruin_count]
    
    # To "remove" in this framework, we effectively return an operator 
    # that rebuilds or modifies. Since we only return ONE operator, 
    # we simulate the "Recreate" by picking one task from the ruined set 
    # and attempting to "Insert" it into a new randomized position.
    
    target_task = random.choice(tasks_to_reinsert)
    
    # 3. RECREATE PHASE: Randomized Position Search
    # We look for a valid insertion point in a random tugboat's route
    potential_tugs = list(range(num_tugs))
    random.shuffle(potential_tugs)
    
    for k in potential_tugs:
        route = sol.routes[k]
        # Skip if tugboat cannot handle the task's HP alone (for simplicity in this operator)
        if tug_hp[k] < task_hp_req[target_task-1]:
            continue
            
        # Try all possible insertion positions
        positions = list(range(len(route) + 1))
        random.shuffle(positions)
        
        for pos in positions:
            # Determine start time based on time window
            # A simple heuristic: start at the earliest possible time
            start_time = task_tw_lower[target_task-1]
            
            # Create the Insert Operator
            # We use medium speeds (1) for simplicity to increase feasibility chances
            try:
                op = InsertTaskOperator(
                    tugboat_ids=[k],
                    task_id=target_task,
                    positions=[pos],
                    start_time=start_time,
                    service_speed=1,
                    transit_speeds_to=[1],
                    transit_speeds_from=[1]
                )
                # Note: In a real ALNS, we'd validate here. 
                # The hyper-heuristic controller will validate the returned operator.
                return op, algorithm_data
            except:
                continue

    # 4. Fallback: If no insertion found, try to append an unsolved task
    all_tasks = set(range(1, num_tasks + 1))
    unsolved = list(all_tasks - set(sol.task_tugboats.keys()))
    if unsolved:
        u_task = random.choice(unsolved)
        t_id_fallback = random.randint(0, num_tugs - 1)
        if tug_hp[t_id_fallback] >= task_hp_req[u_task-1]:
            op = AppendTaskOperator(
                tugboat_ids=[t_id_fallback],
                task_id=u_task,
                start_time=task_tw_lower[u_task-1],
                service_speed=1,
                transit_speeds_to=1
            )
            return op, algorithm_data

    return None, algorithm_data
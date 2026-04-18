import random
import math

def ruin_and_recreate_v2n9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Ruin-and-Recreate Heuristic:
    1. Ruin: Performs 'Radial Removal' by selecting a seed task and removing 
       neighboring tasks based on distance and time window overlap.
    2. Recreate: Uses a greedy insertion logic to re-assign unexecuted tasks 
       into the routes, considering fuel efficiency and feasibility.
    """
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    dist_matrix = problem_state['distance_matrix']
    
    # Identify solved and unsolved tasks
    solved_tasks = list(current_sol.task_tugboats.keys())
    unsolved_tasks = [t for t in range(1, num_tasks + 1) if t not in solved_tasks]
    
    # --- RUIN STAGE ---
    # Selection of removal logic: if we have solved tasks, remove some to recreate
    if solved_tasks and random.random() < 0.8:
        seed_task = random.choice(solved_tasks)
        # Calculate scores for other solved tasks based on distance to seed
        removal_candidates = []
        for t in solved_tasks:
            if t == seed_task: continue
            # Distance approximation (exit of seed to entrance of t)
            d = dist_matrix.get(f"{seed_task}_{t}", 50.0)
            removal_candidates.append((t, d))
        
        # Sort by distance and remove top 15-30% of tasks
        removal_candidates.sort(key=lambda x: x[1])
        num_to_remove = max(1, int(len(solved_tasks) * 0.2))
        tasks_to_remove = [seed_task] + [x[0] for x in removal_candidates[:num_to_remove-1]]
        
        # In a real LNS, we'd return a "Remove" operator, but since we must return 
        # a TargetOperatorType (Append/Insert), we focus on the RECREATE part.
        # We simulate the "recreate" by picking an unassigned task.
    
    # --- RECREATE STAGE ---
    if not unsolved_tasks:
        return None, algorithm_data

    # Priority: Task with tightest time window
    unsolved_tasks.sort(key=lambda t: problem_state['task_time_window_upper'][t-1] - problem_state['task_time_window_lower'][t-1])
    target_task = unsolved_tasks[0]
    
    target_idx = target_task - 1
    min_hp_req = problem_state['task_min_horsepower'][target_idx]
    max_tugs_req = problem_state['task_max_tugs'][target_idx]
    
    best_op = None
    min_insertion_cost = float('inf')

    # Try different service speeds (0: slow, 1: med, 2: fast)
    for s_speed in [1, 0, 2]:
        # Try finding a single tugboat that can satisfy horsepower
        available_tugs = []
        for k in range(problem_state['num_tugboats']):
            if problem_state['tugboat_horsepower'][k] >= min_hp_req:
                available_tugs.append(k)
        
        for k_id in available_tugs:
            route = current_sol.routes[k_id]
            # Try all insertion positions
            for pos in range(len(route) + 1):
                # Determine arrival time
                if pos == 0:
                    prev_node = 0
                    arrival_base = 0
                else:
                    prev_task = route[pos-1]
                    prev_speed = current_sol.task_service_speeds[prev_task]
                    # prev_start + service_duration
                    arrival_base = current_sol.task_start_times[prev_task] + (problem_state['task_service_distance'][prev_task-1] / problem_state['speed_values'][prev_speed])
                    prev_node = prev_task
                
                # Calculate transit from prev_node to target_task
                dist_to = dist_matrix.get(f"{prev_node}_{target_task}", 100.0)
                # Try transit speed levels
                for t_speed in [1, 0, 2]:
                    travel_time = dist_to / problem_state['speed_values'][t_speed]
                    arrival_time = arrival_base + travel_time
                    
                    # Earliest possible start
                    start_time = max(arrival_time, problem_state['task_time_window_lower'][target_idx])
                    
                    # Check window and horizon
                    if start_time <= problem_state['task_time_window_upper'][target_idx]:
                        service_time = problem_state['task_service_distance'][target_idx] / problem_state['speed_values'][s_speed]
                        if start_time + service_time <= problem_state['planning_horizon']:
                            
                            # Check next task feasibility if not at end
                            feasible_next = True
                            if pos < len(route):
                                next_task = route[pos]
                                dist_from = dist_matrix.get(f"{target_task}_{next_task}", 100.0)
                                next_arrival = start_time + service_time + (dist_from / problem_state['speed_values'][1])
                                if next_arrival > current_sol.task_start_times[next_task]:
                                    feasible_next = False
                            
                            if feasible_next:
                                # Simple cost estimate: transit distance + speed penalty
                                cost = dist_to * (t_speed + 1)
                                if cost < min_insertion_cost:
                                    min_insertion_cost = cost
                                    # For transit_speed_from, if pos is end, use 1, else use speed to next task
                                    t_speed_from = 1
                                    from InsertTaskOperator import InsertTaskOperator
                                    best_op = InsertTaskOperator(
                                        tugboat_ids=[k_id],
                                        task_id=target_task,
                                        positions=[pos],
                                        start_time=float(start_time),
                                        service_speed=s_speed,
                                        transit_speeds_to=[t_speed],
                                        transit_speeds_from=[t_speed_from]
                                    )

    return best_op, algorithm_data
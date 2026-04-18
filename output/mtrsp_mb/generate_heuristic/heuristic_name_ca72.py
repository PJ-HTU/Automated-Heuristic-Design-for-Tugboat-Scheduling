from src.problems.mtrsp_mb.components import *

def heuristic_name_ca72(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Nearest Neighbor Spatial-Temporal Proximity Heuristic.

    This heuristic identifies the most efficient next task to append to an existing tugboat route.
    It calculates a proximity score for all uncompleted tasks relative to each tugboat's current 
    end-of-route position and time.

    Algorithm Workflow:
    1. Identify all uncompleted tasks (tasks not present in any tugboat route).
    2. For each tugboat, determine its current location (either its home base or the exit of its last task)
       and its current available time (after finishing its last task).
    3. For every (tugboat, uncompleted task) pair:
       a. Check if the tugboat has enough horsepower to potentially serve the task (single-tugboat logic).
       b. Calculate the arrival time at the task entrance.
       c. Calculate the earliest possible start time (max of arrival time and task's time window lower bound).
       d. Verify if this start time respects the task's time window upper bound and planning horizon.
       e. Calculate a 'Proximity Score' = (Travel Time * alpha) + (Wait Time * beta).
    4. Select the (tugboat, task) pair with the minimum score.
    5. Return an AppendTaskOperator for that specific tugboat and task.

    Hyper-parameters in kwargs:
    - alpha (float): Weight for travel time in the proximity score. Default is 1.0.
    - beta (float): Weight for waiting time in the proximity score. Default is 0.5.
    - min_hp_threshold (float): Only consider tugboats that provide at least this fraction of the 
      task's min horsepower (useful for collaborative tasks). Default is 0.1 (10%).

    Returns:
        AppendTaskOperator: The operator to append the best found task to the best tugboat route.
        dict: Empty dictionary as no persistent algorithm data needs updating.
    """
    # 1. Extract necessary data from problem_state
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    planning_horizon = problem_state['planning_horizon']
    tug_base_map = problem_state['tugboat_base_assignment']
    
    # 2. Get hyper-parameters
    alpha = kwargs.get('alpha', 1.0)
    beta = kwargs.get('beta', 0.5)
    min_hp_threshold = kwargs.get('min_hp_threshold', 0.1)

    # 3. Identify uncompleted tasks (z_s = 0)
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, {}

    best_candidate = None
    min_score = float('inf')

    # 4. Iterate through each tugboat to find the best next task
    for k in range(num_tugboats):
        route = sol.routes[k]
        home_base = tug_base_map[k] # e.g., -1
        
        # Determine current location node and time
        if not route:
            current_node = str(home_base)
            current_time = 0.0
        else:
            last_task = route[-1]
            current_node = str(last_task)
            # Finish time of last task
            current_time = sol.task_start_times[last_task] + task_service_time[last_task-1]

        for s in uncompleted_tasks:
            # Horsepower heuristic check: Does this tugboat contribute significantly?
            if tug_hp[k] < (task_min_hp[s-1] * min_hp_threshold) and task_min_hp[s-1] > 0:
                continue
                
            # Get travel time from current node (base or task exit) to task entrance
            # Format: 'b_j' or 'i_j'
            key = f"{current_node}_{s}"
            travel_time = time_matrix.get(key)
            
            if travel_time is None:
                continue
                
            arrival_time = current_time + travel_time
            start_time = max(arrival_time, task_tw_lower[s-1])
            
            # Check feasibility: Time window and planning horizon
            if start_time > task_tw_upper[s-1]:
                continue
            if start_time + task_service_time[s-1] > planning_horizon:
                continue
            
            # Additional check: Can the tugboat return home after this task?
            # Node for base destination is num_tasks + abs(home_base)
            dest_node = num_tasks + abs(home_base)
            return_key = f"{s}_{dest_node}"
            return_travel = time_matrix.get(return_key, 0)
            if start_time + task_service_time[s-1] + return_travel > planning_horizon:
                continue

            # Calculate proximity score
            wait_time = max(0.0, task_tw_lower[s-1] - arrival_time)
            score = (alpha * travel_time) + (beta * wait_time)
            
            if score < min_score:
                min_score = score
                best_candidate = (k, s, start_time)

    # 5. Return the operator if a valid pair was found
    if best_candidate:
        tugboat_id, task_id, start_time = best_candidate
        return AppendTaskOperator(tugboat_ids=tugboat_id, task_id=task_id, start_time=start_time), {}

    return None, {}
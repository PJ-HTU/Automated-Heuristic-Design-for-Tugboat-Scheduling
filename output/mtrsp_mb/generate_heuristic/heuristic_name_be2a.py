from src.problems.mtrsp_mb.components import Solution, AppendTaskOperator
import math

def heuristic_name_be2a(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """ Horsepower-Density Greedy Construction Heuristic.
    
    This algorithm ranks uncompleted tasks based on their 'Horsepower Density' (required horsepower 
    divided by the width of their time window). Higher density tasks are prioritized.
    For the highest density task, it attempts to find a 'squad' of tugboats from a single base 
    that can collaboratively serve the task. It prioritizes bases that have the most available 
    tugboats and can satisfy the task's horsepower and time window requirements.

    Args:
        problem_state (dict): Contains input data and current solution state.
            Necessary keys:
            - num_tasks, num_tugboats, num_bases
            - task_min_horsepower, task_max_tugs
            - task_time_window_lower, task_time_window_upper, task_service_time
            - tugboat_horsepower, tugboat_base_assignment, base_capacity
            - time_matrix, current_solution, validation_solution
        algorithm_data (dict): Not explicitly used for state persistence in this constructive step.
        **kwargs: Hyper-parameters:
            - density_epsilon (float): Small value to avoid division by zero. Default: 0.01.
            - min_wait_time (float): Buffer added to travel time for start time estimation. Default: 0.0.

    Returns:
        tuple: (AppendTaskOperator or None, updated_algorithm_data)
        Returns an AppendTaskOperator to add the task to the selected tugboat routes.
        Returns None if no feasible task-squad assignment is found.
    """

    # 1. Extract Hyper-parameters
    epsilon = kwargs.get('density_epsilon', 0.01)
    wait_buffer = kwargs.get('min_wait_time', 0.0)

    # 2. Extract Problem Data
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_hp_req = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    tug_bases = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    validate = problem_state['validation_solution']

    # 3. Identify Uncompleted Tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]

    if not uncompleted_tasks:
        return None, {}

    # 4. Rank Tasks by Horsepower Density
    # Density = HP_req / (Upper_TW - Lower_TW + epsilon)
    task_rankings = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        density = task_hp_req[idx] / (max(window_width, 0) + epsilon)
        task_rankings.append((t_id, density))

    # Sort descending by density
    task_rankings.sort(key=lambda x: x[1], reverse=True)

    # 5. Try to find a feasible squad for the highest density tasks
    for task_id, _ in task_rankings:
        t_idx = task_id - 1
        required_hp = task_hp_req[t_idx]
        max_allowed_tugs = task_max_tugs[t_idx]
        
        # Group available tugboats by their home base
        base_candidates = {b_id: [] for b_id in range(-1, -num_bases - 1, -1)}
        
        for k_id in range(num_tugboats):
            home_base = tug_bases[k_id]
            route = sol.routes[k_id]
            
            # Find current location and time of tugboat k
            if not route:
                # Tugboat is at its home base origin
                curr_node = str(home_base)
                curr_time = 0.0
            else:
                # Tugboat is at the exit of its last task
                last_task = route[-1]
                curr_node = str(last_task)
                curr_time = sol.task_start_times[last_task] + problem_state['task_service_time'][last_task-1]
            
            # Travel time to task entrance
            travel_key = f"{curr_node}_{task_id}"
            if travel_key in time_matrix:
                arrival_time = curr_time + time_matrix[travel_key]
                earliest_start = max(arrival_time + wait_buffer, tw_lower[t_idx])
                
                # Check if tugboat can arrive before task time window closes
                if earliest_start <= tw_upper[t_idx]:
                    base_candidates[home_base].append({
                        'id': k_id,
                        'hp': tug_hp[k_id],
                        'earliest_start': earliest_start
                    })

        # Evaluate bases: can we form a squad?
        best_squad = None
        best_start_time = None

        # Sort bases by number of available candidates to spread load
        sorted_bases = sorted(base_candidates.keys(), key=lambda b: len(base_candidates[b]), reverse=True)

        for b_id in sorted_bases:
            candidates = base_candidates[b_id]
            if not candidates:
                continue
            
            # Sort candidates by HP descending to meet requirement with fewer vessels
            candidates.sort(key=lambda x: x['hp'], reverse=True)
            
            squad_ids = []
            squad_hp = 0.0
            latest_arrival = 0.0
            
            for cand in candidates:
                squad_ids.append(cand['id'])
                squad_hp += cand['hp']
                latest_arrival = max(latest_arrival, cand['earliest_start'])
                
                # Check if requirements met
                if squad_hp >= required_hp and len(squad_ids) <= max_allowed_tugs:
                    # Valid squad found for this base
                    # Check if the whole squad can start at the same time
                    if latest_arrival <= tw_upper[t_idx]:
                        best_squad = squad_ids
                        best_start_time = latest_arrival
                        break
                
                if len(squad_ids) >= max_allowed_tugs:
                    break
            
            if best_squad:
                # Verify fuel/feasibility using the operator and validation_solution
                op = AppendTaskOperator(tugboat_ids=best_squad, task_id=task_id, start_time=best_start_time)
                new_sol = op.run(sol)
                if validate(new_sol):
                    return op, {}
                else:
                    # Reset and try next base
                    best_squad = None

    # If no task could be assigned
    return None, {}
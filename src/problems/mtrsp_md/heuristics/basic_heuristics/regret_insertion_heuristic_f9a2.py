import math

def regret_insertion_heuristic_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic for the MTRSP-MB problem.
    This strategy prioritizes tasks with the highest 'regret' (opportunity cost) 
    between their best and second-best insertion options.
    """
    # 1. Extract problem constraints and current state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # Identify unassigned tasks
    assigned_tasks = set(current_sol.task_tugboats.keys())
    unassigned_tasks = [i for i in range(1, num_tasks + 1) if i not in assigned_tasks]
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Evaluate insertion options for each unassigned task
    task_regrets = []
    
    for task_id in unassigned_tasks:
        insertion_options = []
        
        # We need to find a set of tugboats that can satisfy the HP requirement
        # For simplicity in this heuristic, we look for individual tugboats or top-k combinations
        for k in range(num_tugboats):
            base_id = tugboat_base[k]
            route = current_sol.routes[k]
            
            # Find all possible insertion positions in the current route
            for pos in range(len(route) + 1):
                # Calculate arrival and start time
                prev_node = base_id if pos == 0 else route[pos-1]
                next_node = (num_tasks - base_id) if pos == len(route) else route[pos]
                
                # Check travel from prev to task
                travel_key = f"{prev_node}_{task_id}"
                if travel_key not in time_matrix: continue
                
                # Timing logic
                if pos == 0:
                    arrival_time = time_matrix[travel_key]
                else:
                    prev_start = current_sol.task_start_times[prev_node]
                    arrival_time = prev_start + task_service_time[prev_node-1] + time_matrix[travel_key]
                
                start_time = max(arrival_time, task_tw_lower[task_id-1])
                
                # Feasibility Checks
                if start_time > task_tw_upper[task_id-1]:
                    continue
                
                # Check return to base or next task
                task_exit_to_next = f"{task_id}_{next_node}"
                if task_exit_to_next not in time_matrix: continue
                
                return_arrival = start_time + task_service_time[task_id-1] + time_matrix[task_exit_to_next]
                
                # If there's a next task, check its TW; if it's the base, check planning horizon
                if pos < len(route):
                    if return_arrival > current_sol.task_start_times[next_node]:
                        continue
                elif return_arrival > problem_state['planning_horizon']:
                    continue
                
                # If tugboat alone satisfies HP
                if tugboat_hp[k] >= task_min_hp[task_id-1]:
                    cost = time_matrix[travel_key] + time_matrix[task_exit_to_next]
                    # Substract current edge cost (prev to next) if it existed
                    if pos < len(route) or pos > 0:
                        direct_key = f"{prev_node}_{next_node}"
                        if direct_key in time_matrix:
                            cost -= time_matrix[direct_key]
                    
                    insertion_options.append({
                        'tugboat_ids': [k],
                        'positions': [pos],
                        'start_time': start_time,
                        'cost': cost
                    })

        # 3. Calculate Regret-2
        if not insertion_options:
            continue
            
        insertion_options.sort(key=lambda x: x['cost'])
        
        best_option = insertion_options[0]
        if len(insertion_options) >= 2:
            regret_value = insertion_options[1]['cost'] - best_option['cost']
        else:
            # High regret if only one option exists
            regret_value = 500.0 
            
        task_regrets.append((regret_value, task_id, best_option))

    # 4. Select task with maximum regret
    if not task_regrets:
        return None, algorithm_data
        
    task_regrets.sort(key=lambda x: x[0], reverse=True)
    _, selected_task_id, best_opt = task_regrets[0]

    # 5. Return the Operator
    operator = InsertTaskOperator(
        tugboat_ids=best_opt['tugboat_ids'],
        task_id=selected_task_id,
        positions=best_opt['positions'],
        start_time=best_opt['start_time']
    )
    
    return operator, algorithm_data
import math

def spatial_clarke_wright_savings_a8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Multi-Base Clarke-Wright Savings heuristic adapted for collaborative tasks.
    Focuses on spatial-temporal savings to build efficient routes globally.
    """
    # 1. Component Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Identify Potential Savings (S_ij = d_bi + d_bj - d_ij)
    # We calculate savings for each tugboat relative to its specific home base
    best_op = None
    max_savings = -float('inf')

    for k in range(num_tugboats):
        base_id = tug_base_map[k]
        route = current_sol.routes[k]
        
        # Determine the current tail of the route (last task or base)
        if not route:
            last_node = base_id
            last_finish_time = 0
        else:
            last_node = route[-1]
            last_finish_time = current_sol.task_start_times[last_node] + task_duration[last_node-1]

        for task_id in uncompleted_tasks:
            # Check if tugboat k can even help with task_id (power check)
            # (In Clarke-Wright, we look for the best task to append)
            
            # Key: Savings = (Time from Base to Task) - (Time from Last Node to Task)
            # This prioritizes tasks that are "on the way" or close to the current position
            key_base_to_task = f"{base_id}_{task_id}"
            key_last_to_task = f"{last_node}_{task_id}"
            
            if key_base_to_task not in time_matrix or key_last_to_task not in time_matrix:
                continue
                
            travel_time = time_matrix[key_last_to_task]
            arrival_time = last_finish_time + travel_time
            
            # Feasibility: Time Window
            if arrival_time > task_tw_upper[task_id-1]:
                continue
            
            start_time = max(arrival_time, task_tw_lower[task_id-1])
            
            # Feasibility: Planning Horizon
            if start_time + task_duration[task_id-1] > problem_state['planning_horizon']:
                continue

            # Clarke-Wright Logic: We prefer the task that maximizes the 'closeness' 
            # while considering the base return penalty
            # Simplified Savings: base_dist - transit_dist
            savings = time_matrix[key_base_to_task] - travel_time
            
            if savings > max_savings:
                # Check if this tugboat actually adds value (Collaborative check)
                current_assigned_hp = sum(tug_hp[tk] for tk in current_sol.task_tugboats.get(task_id, []))
                if current_assigned_hp < task_min_hp[task_id-1]:
                    max_savings = savings
                    best_op = {
                        'tugboat_id': k,
                        'task_id': task_id,
                        'start_time': start_time
                    }

    if not best_op:
        return None, algorithm_data

    # 3. Execution via Append (since Savings logic builds sequences)
    # We use AppendTaskOperator to extend the route of the chosen tugboat
    from mtrsp_md_utils import AppendTaskOperator
    
    operator = AppendTaskOperator(
        tugboat_ids=best_op['tugboat_id'],
        task_id=best_op['task_id'],
        start_time=best_op['start_time']
    )

    return operator, algorithm_data
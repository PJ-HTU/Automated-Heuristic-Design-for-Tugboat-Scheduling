import random

def regret_based_insertion_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic for MTRSP-MB.
    Strategy: For each uncompleted task, calculate the insertion cost into the best and 
    second-best tugboat routes. The task with the largest difference (regret) is inserted.
    """
    # 1. Extract problem parameters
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
    
    # Identify uncompleted tasks (1-indexed)
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Define insertion evaluation logic
    def evaluate_insertion(task_id, tug_id):
        """Calculates cost and feasible start time for inserting task_id at the end of tug_id's route."""
        route = current_sol.routes[tug_id]
        home_base = tug_base_map[tug_id]
        
        # Determine current location and time
        if not route:
            # Traveling from base
            prev_node = str(home_base)
            arrival_time = 0
        else:
            # Traveling from last task
            prev_node = str(route[-1])
            prev_start = current_sol.task_start_times[route[-1]]
            arrival_time = prev_start + service_times[route[-1]-1]
        
        travel_key = f"{prev_node}_{task_id}"
        if travel_key not in time_matrix:
            return float('inf'), None
        
        travel_time = time_matrix[travel_key]
        earliest_start = max(arrival_time + travel_time, tw_lower[task_id-1])
        
        # Check constraints: Time Window and Planning Horizon
        if earliest_start > tw_upper[task_id-1] or earliest_start + service_times[task_id-1] > problem_state['planning_horizon']:
            return float('inf'), None
            
        # Basic fuel check (simplified for heuristic)
        fuel_consumption = problem_state['tugboat_beta'][tug_id] * tug_hp[tug_id] * travel_time
        if fuel_consumption > problem_state['tugboat_fuel_capacity'][tug_id] * 0.5: # Safety buffer
            return float('inf'), None
            
        return travel_time, earliest_start

    # 3. Calculate Regret for each uncompleted task
    regret_list = []
    
    for task_id in uncompleted_tasks:
        insertion_costs = []
        
        # Try inserting into every tugboat
        for k in range(num_tugboats):
            cost, start = evaluate_insertion(task_id, k)
            if cost != float('inf'):
                insertion_costs.append((cost, k, start))
        
        if not insertion_costs:
            continue
            
        # Sort by cost ascending
        insertion_costs.sort(key=lambda x: x[0])
        
        # Calculate Regret-2
        best_cost = insertion_costs[0][0]
        second_best_cost = insertion_costs[1][0] if len(insertion_costs) > 1 else problem_state['big_M']
        regret_val = second_best_cost - best_cost
        
        regret_list.append({
            'task_id': task_id,
            'regret': regret_val,
            'best_tug': insertion_costs[0][1],
            'start_time': insertion_costs[0][2]
        })

    if not regret_list:
        return None, algorithm_data

    # 4. Select task with maximum regret
    regret_list.sort(key=lambda x: x['regret'], reverse=True)
    target = regret_list[0]
    
    # 5. Handle collaborative requirements
    # If the task requires more horsepower than the best tugboat provides
    needed_hp = task_min_hp[target['task_id']-1]
    assigned_tugs = [target['best_tug']]
    current_hp = tug_hp[target['best_tug']]
    
    if current_hp < needed_hp:
        # Find additional tugboats that can reach the task by the target start time
        for k in range(num_tugboats):
            if k == target['best_tug']: continue
            cost, start = evaluate_insertion(target['task_id'], k)
            if start is not None and start <= target['start_time'] + 0.5: # Small buffer for alignment
                assigned_tugs.append(k)
                current_hp += tug_hp[k]
                if current_hp >= needed_hp or len(assigned_tugs) >= task_max_tugs[target['task_id']-1]:
                    break

    # 6. Return Operator
    from mtrsp_md_framework import AppendTaskOperator
    
    # Ensure HP requirement met or just proceed with best effort if heuristic is part of a larger meta-strategy
    operator = AppendTaskOperator(
        tugboat_ids=assigned_tugs,
        task_id=target['task_id'],
        start_time=target['start_time']
    )
    
    return operator, algorithm_data
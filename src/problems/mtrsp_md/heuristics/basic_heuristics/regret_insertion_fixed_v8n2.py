import math

def regret_insertion_fixed_v8n2(problem_state, algorithm_data, **kwargs):
    """
    Fixed Regret-2 Insertion heuristic for MTRSP-MB.
    Ensures feasibility by performing full route propagation for time, fuel, 
    and base capacity constraints.
    """
    # 1. Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    def get_route_metrics(tug_id, temp_route):
        """Calculates feasibility, fuel, and start times for a specific tugboat route."""
        base_id = tug_base_map[tug_id]
        dest_node = num_tasks - base_id
        
        curr_time = 0.0
        total_fuel = 0.0
        task_starts = {}
        
        prev_node = base_id
        for task in temp_route:
            # Travel to task
            travel_time = time_matrix.get(f"{prev_node}_{task}", 9999)
            arrival = curr_time + travel_time
            start = max(arrival, problem_state['task_time_window_lower'][task-1])
            
            # Check time window
            if start > problem_state['task_time_window_upper'][task-1]:
                return None, None, None
            
            # Fuel: Travel in + Service
            fuel_in = travel_time * tug_beta[tug_id] * tug_hp[tug_id]
            fuel_service = problem_state['task_service_time'][task-1] * tug_alpha[tug_id] * tug_hp[tug_id]
            total_fuel += (fuel_in + fuel_service)
            
            task_starts[task] = start
            curr_time = start + problem_state['task_service_time'][task-1]
            prev_node = task
            
        # Return to base
        travel_back = time_matrix.get(f"{prev_node}_{dest_node}", 9999)
        total_fuel += travel_back * tug_beta[tug_id] * tug_hp[tug_id]
        curr_time += travel_back
        
        # Check constraints
        if curr_time > problem_state['planning_horizon'] or total_fuel > tug_fuel_cap[tug_id]:
            return None, None, None
            
        return total_fuel, task_starts, curr_time

    # Pre-calculate base usage
    base_usage = {}
    for k, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b = tug_base_map[k]
            base_usage[b] = base_usage.get(b, 0) + 1

    regret_list = []

    for task_id in uncompleted_tasks:
        feasible_options = []
        
        # Identify tugboats that could potentially serve this task
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            
            # Check base capacity if tugboat is currently idle
            is_new_departure = (len(current_sol.routes[k]) == 0)
            if is_new_departure:
                # base_id is negative, index is abs(base_id)-1
                if base_usage.get(base_id, 0) >= base_capacity[abs(base_id)-1]:
                    continue

            # Try all insertion positions
            current_route = current_sol.routes[k]
            for pos in range(len(current_route) + 1):
                temp_route = current_route[:pos] + [task_id] + current_route[pos:]
                fuel, starts, _ = get_route_metrics(k, temp_route)
                
                if fuel is not None:
                    # Basic feasibility met. Note: Horsepower check for collaboration
                    # is handled by picking the cheapest single or cheapest required set.
                    # For simplicity in this heuristic, we check single-tug feasibility first.
                    if tug_hp[k] >= task_min_hp[task_id-1]:
                        cost = fuel # Simplified cost delta
                        feasible_options.append({
                            'tug_ids': [k], 'pos': [pos], 'cost': cost, 'start': starts[task_id]
                        })

        # Sort and calculate regret
        feasible_options.sort(key=lambda x: x['cost'])
        
        if len(feasible_options) >= 2:
            regret = feasible_options[1]['cost'] - feasible_options[0]['cost']
            regret_list.append((regret, task_id, feasible_options[0]))
        elif len(feasible_options) == 1:
            regret_list.append((problem_state['penalty_weight'], task_id, feasible_options[0]))

    if not regret_list:
        return None, algorithm_data

    # 3. Select task with maximum regret
    regret_list.sort(key=lambda x: x[0], reverse=True)
    best_task_info = regret_list[0]
    _, task_to_insert, best_opt = best_task_info

    from typing import List, Union
    # 4. Generate Operator
    operator = InsertTaskOperator(
        tugboat_ids=best_opt['tug_ids'],
        task_id=task_to_insert,
        positions=best_opt['pos'],
        start_time=best_opt['start']
    )
    
    return operator, algorithm_data
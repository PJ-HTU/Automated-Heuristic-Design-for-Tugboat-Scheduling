def regret_2_insertion_with_base_balancing_v9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-k (k=2) insertion heuristic. 
    Selects the task with the largest difference between its best and second-best 
    insertion cost to minimize the 'regret' of not assigning it to its optimal tugboats.
    """
    import math

    # 1. Initialization and Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Helper: Calculate arrival time and fuel at a task for a specific tugboat
    def get_insertion_feasibility(tug_id, task_id):
        route = current_sol.routes[tug_id]
        base_id = problem_state['tugboat_base_assignment'][tug_id]
        
        # Determine last node in current route
        if not route:
            prev_node = str(base_id)
            arrival_at_prev_exit = 0.0
        else:
            prev_node = str(route[-1])
            arrival_at_prev_exit = current_sol.task_start_times[route[-1]] + problem_state['task_service_time'][route[-1]-1]
        
        # Travel time from last node to new task entrance
        travel_key = f"{prev_node}_{task_id}"
        travel_time = problem_state['time_matrix'].get(travel_key, problem_state['big_M'])
        
        earliest_start = max(arrival_at_prev_exit + travel_time, problem_state['task_time_window_lower'][task_id-1])
        
        # Check time window
        if earliest_start > problem_state['task_time_window_upper'][task_id-1]:
            return None
        
        # Check planning horizon
        if earliest_start + problem_state['task_service_time'][task_id-1] > problem_state['planning_horizon']:
            return None
            
        # Check return to base feasibility (approximate)
        return_key = f"{task_id}_{num_tasks + abs(base_id)}"
        return_time = problem_state['time_matrix'].get(return_key, problem_state['big_M'])
        if earliest_start + problem_state['task_service_time'][task_id-1] + return_time > problem_state['planning_horizon']:
            return None

        # Marginal fuel cost (Travel to task + Service)
        hp = problem_state['tugboat_horsepower'][tug_id]
        fuel = (travel_time * problem_state['tugboat_beta'][tug_id] * hp) + \
               (problem_state['task_service_time'][task_id-1] * problem_state['tugboat_alpha'][tug_id] * hp)
        
        return {"start_time": earliest_start, "fuel": fuel}

    # 2. Evaluate Regret for each uncompleted task
    task_candidates = []

    for task_id in uncompleted_tasks:
        possible_tug_costs = []
        min_hp = problem_state['task_min_horsepower'][task_id-1]
        max_tugs = problem_state['task_max_tugs'][task_id-1]
        
        # Find all tugboats that can individually reach this task
        valid_tugs = []
        for k in range(num_tugboats):
            res = get_insertion_feasibility(k, task_id)
            if res:
                valid_tugs.append((k, res['fuel'], res['start_time']))
        
        # Sort tugboats by fuel cost for this task
        valid_tugs.sort(key=lambda x: x[1])
        
        # Simple coalition building: pick tugboats until HP is met
        # To find 'best' and 'second best' coalitions for regret
        combinations = []
        # Attempt to find at least 2 distinct coalitions (greedy sets)
        for offset in range(min(len(valid_tugs), 3)):
            current_hp = 0
            current_fuel = 0
            current_tugs = []
            latest_arrival = 0
            
            for i in range(offset, len(valid_tugs)):
                k_idx, f, t = valid_tugs[i]
                current_hp += problem_state['tugboat_horsepower'][k_idx]
                current_fuel += f
                current_tugs.append(k_idx)
                latest_arrival = max(latest_arrival, t)
                
                if current_hp >= min_hp:
                    if len(current_tugs) <= max_tugs:
                        combinations.append({"tugs": current_tugs, "cost": current_fuel, "time": latest_arrival})
                    break
        
        combinations.sort(key=lambda x: x['cost'])
        
        if not combinations:
            continue
            
        # Regret-2 calculation
        best_cost = combinations[0]['cost']
        second_best_cost = combinations[1]['cost'] if len(combinations) > 1 else problem_state['penalty_weight']
        regret_value = second_best_cost - best_cost
        
        task_candidates.append({
            "task_id": task_id,
            "regret": regret_value,
            "best_tugs": combinations[0]['tugs'],
            "best_time": combinations[0]['time']
        })

    if not task_candidates:
        return None, algorithm_data

    # 3. Decision: Pick task with MAX regret
    # This minimizes the potential loss of not picking the best option now
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_candidates[0]

    # 4. Generate Operator
    from typing import List, Dict, Union
    
    # Using AppendTaskOperator as it fits the constructive logic of this regret heuristic
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['best_tugs'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['best_time']
    )

    # Update algorithm data for tracking
    algorithm_data['last_regret_value'] = best_candidate['regret']
    algorithm_data['processed_tasks_count'] = algorithm_data.get('processed_tasks_count', 0) + 1

    return operator, algorithm_data
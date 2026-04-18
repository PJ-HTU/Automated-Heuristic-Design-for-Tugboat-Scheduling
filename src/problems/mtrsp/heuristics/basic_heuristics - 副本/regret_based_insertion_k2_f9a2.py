from src.problems.mtrsp.components import Solution, InsertTaskOperator
import math

def regret_based_insertion_k2_f9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a 2-regret insertion heuristic.
    Strategy: For each unassigned task, find the best and second-best insertion positions.
    The task with the largest difference (regret) between these two is selected.
    """
    input_data = problem_state
    solution = input_data['current_solution']
    unassigned_tasks = input_data['get_unassigned_tasks'](solution)
    
    if not unassigned_tasks:
        return None, algorithm_data

    task_regret_data = []

    for task_id in unassigned_tasks:
        # Indexing adjustment for input lists
        idx = task_id - 1
        req_hp = input_data['task_min_horsepower'][idx]
        max_tugs = input_data['task_max_tugs'][idx]
        tw_low = input_data['task_time_window_lower'][idx]
        tw_high = input_data['task_time_window_upper'][idx]
        duration = input_data['task_service_time'][idx]

        insertion_options = []

        # Evaluate every tugboat for this task
        for k in range(input_data['num_tugboats']):
            tug_state = input_data['get_tugboat_state'](k, solution)
            arrival_time = input_data['compute_arrival_time'](k, task_id, solution)
            
            # Check Earliest Start and Time Window
            start_time = max(arrival_time, tw_low)
            
            if start_time <= tw_high and (start_time + duration) <= input_data['planning_horizon']:
                # Calculate simple cost: fuel increment (Transit + Service)
                # Transit: Current loc -> Task entrance
                # Service: α * HP * duration
                curr_loc = tug_state['current_location']
                travel_key = f"{curr_loc}_{task_id}"
                travel_time = input_data['time_matrix'].get(travel_key, input_data['big_M'])
                
                if travel_time < input_data['big_M']:
                    fuel_cost = (input_data['tugboat_beta'][k] * input_data['tugboat_horsepower'][k] * travel_time) + \
                                (input_data['tugboat_alpha'][k] * input_data['tugboat_horsepower'][k] * duration)
                    
                    # Check fuel capacity (basic check)
                    used_fuel = input_data['get_tugboat_fuel_used'](k, solution)
                    if used_fuel + fuel_cost <= input_data['tugboat_fuel_capacity'][k]:
                        insertion_options.append({
                            'tug_id': k,
                            'cost': fuel_cost,
                            'start_time': start_time
                        })

        # Multi-tugboat handling: filter to find combinations if req_hp > single tugboat
        # Here we simplify by picking the best single or best pair to avoid combinatorial explosion
        valid_combos = []
        # Case A: Single tugboat
        for opt in insertion_options:
            if input_data['tugboat_horsepower'][opt['tug_id']] >= req_hp:
                valid_combos.append(([opt['tug_id']], opt['cost'], opt['start_time']))
        
        # Case B: Double tugboat (if allowed)
        if max_tugs >= 2:
            for i in range(len(insertion_options)):
                for j in range(i + 1, len(insertion_options)):
                    opt1, opt2 = insertion_options[i], insertion_options[j]
                    if input_data['tugboat_horsepower'][opt1['tug_id']] + input_data['tugboat_horsepower'][opt2['tug_id']] >= req_hp:
                        combined_cost = opt1['cost'] + opt2['cost']
                        sync_start = max(opt1['start_time'], opt2['start_time'])
                        if sync_start <= tw_high:
                            valid_combos.append(([opt1['tug_id'], opt2['tug_id']], combined_cost, sync_start))

        if not valid_combos:
            continue

        # Sort combos by cost
        valid_combos.sort(key=lambda x: x[1])
        
        best_cost = valid_combos[0][1]
        second_best_cost = valid_combos[1][1] if len(valid_combos) > 1 else best_cost + input_data['penalty_weight']
        regret_value = second_best_cost - best_cost
        
        task_regret_data.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_combo': valid_combos[0]
        })

    if not task_regret_data:
        return None, algorithm_data

    # Select task with MAX regret
    task_regret_data.sort(key=lambda x: x['regret'], reverse=True)
    best_target = task_regret_data[0]
    
    tugs = best_target['best_combo'][0]
    start_t = best_target['best_combo'][2]
    
    # Calculate positions: Append to end of current routes
    positions = [len(solution.routes[tid]) for tid in tugs]
    
    operator = InsertTaskOperator(
        tugboat_ids=tugs,
        task_id=best_target['task_id'],
        positions=positions,
        start_time=start_t
    )
    
    return operator, algorithm_data
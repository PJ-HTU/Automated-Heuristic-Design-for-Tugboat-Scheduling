from src.problems.mtrsp.components import *
import math

def regret_k_insertion_a9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Regret-2 Insertion strategy. 
    It selects the task that has the largest difference between its 
    best and second-best insertion costs across the fleet.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_service_time = problem_state['task_service_time']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        duration = task_service_time[idx]
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Candidate tugboats for this task
        candidate_options = []
        
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Key for time matrix
            key = f"{curr_loc}_{task_id}" if curr_loc != 0 else f"0_{task_id}"
            travel_time = time_matrix.get(key, float('inf'))
            arrival_time = curr_time + travel_time
            
            # Feasibility: Time Window
            start_time = max(arrival_time, a_s)
            if start_time > b_s:
                continue
                
            # Feasibility: Fuel
            # Basic estimate: transit to task + service duration
            transit_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time
            service_fuel = problem_state['tugboat_alpha'][k] * tug_hp[k] * duration
            # Estimated return to depot fuel
            return_key = f"{task_id}_{num_tasks + 1}"
            return_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * time_matrix.get(return_key, 0)
            
            if (problem_state['get_tugboat_fuel_used'](k) + transit_fuel + service_fuel + return_fuel) > problem_state['tugboat_fuel_capacity'][k]:
                continue
            
            cost = transit_fuel + service_fuel
            candidate_options.append({'k': k, 'cost': cost, 'start': start_time})

        # Find best combination of tugboats to satisfy horsepower
        if not candidate_options:
            continue
            
        # Sort candidates by cost
        candidate_options.sort(key=lambda x: x['cost'])
        
        feasible_combinations = []
        # Simple greedy approach to find the 'best' and 'second best' sets for this task
        # Best set:
        current_hp = 0
        used_tugs = []
        total_cost = 0
        max_start = 0
        
        for opt in candidate_options:
            used_tugs.append(opt['k'])
            current_hp += tug_hp[opt['k']]
            total_cost += opt['cost']
            max_start = max(max_start, opt['start'])
            if current_hp >= min_hp_req and len(used_tugs) <= max_tugs_allowed:
                feasible_combinations.append((total_cost, used_tugs[:], max_start))
                break
        
        # Second best set (by skipping the very best single tugboat from the first set)
        if len(candidate_options) > 1:
            current_hp = 0
            used_tugs = []
            total_cost = 0
            max_start = 0
            for opt in candidate_options[1:]:
                used_tugs.append(opt['k'])
                current_hp += tug_hp[opt['k']]
                total_cost += opt['cost']
                max_start = max(max_start, opt['start'])
                if current_hp >= min_hp_req and len(used_tugs) <= max_tugs_allowed:
                    feasible_combinations.append((total_cost, used_tugs[:], max_start))
                    break

        if len(feasible_combinations) >= 1:
            best_cost = feasible_combinations[0][0]
            # Regret is difference to second best, or a large value if no second best exists
            regret = (feasible_combinations[1][0] - best_cost) if len(feasible_combinations) > 1 else 5000.0
            task_regrets.append({
                'task_id': task_id,
                'regret': regret,
                'tugs': feasible_combinations[0][1],
                'start': feasible_combinations[0][2]
            })

    if not task_regrets:
        return None, algorithm_data

    # Sort by descending regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_regrets[0]
    
    # Create the operator (Append to end because get_tugboat_state looks at the end of the route)
    # AppendTaskOperator and InsertTaskOperator are similar if inserting at the end
    op = AppendTaskOperator(
        tugboat_ids=best_candidate['tugs'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start']
    )
    
    return op, algorithm_data
from src.problems.mtrsp.components import *
import math

def regret_based_insertion_v8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a 2-regret insertion heuristic for MTRSP.
    Focuses on the difference in cost between the best and second-best insertion 
    options to prioritize tasks that are 'hard' to place.
    """
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned:
        return None, algorithm_data

    task_regrets = []
    
    for task_id in unassigned:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_low = problem_state['task_time_window_lower'][idx]
        tw_high = problem_state['task_time_window_upper'][idx]
        dur = problem_state['task_service_time'][idx]
        
        insertion_options = []
        
        # We look for feasible tugboat combinations
        # For simplicity and performance, we evaluate single tugboats and pairs
        potential_tugs = []
        for k in range(problem_state['num_tugboats']):
            state = problem_state['get_tugboat_state'](k, current_sol)
            arr_time = problem_state['compute_arrival_time'](k, task_id, current_sol)
            start_time = max(arr_time, tw_low)
            
            # Check feasibility: Time window and planning horizon
            if start_time <= tw_high and (start_time + dur) <= problem_state['planning_horizon']:
                # Basic Fuel check (simplified estimate)
                potential_tugs.append((k, start_time))

        # Evaluate Single Tugboat Insertions
        for k, start_time in potential_tugs:
            if problem_state['tugboat_horsepower'][k] >= min_hp:
                # Calculate marginal fuel cost
                cost = (problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * dur)
                insertion_options.append({'tugs': [k], 'start': start_time, 'cost': cost})
        
        # Evaluate Best Pair Insertions (if task allows and single not enough/optimal)
        if max_tugs >= 2:
            for i in range(len(potential_tugs)):
                for j in range(i + 1, len(potential_tugs)):
                    k1, t1 = potential_tugs[i]
                    k2, t2 = potential_tugs[j]
                    if (problem_state['tugboat_horsepower'][k1] + problem_state['tugboat_horsepower'][k2]) >= min_hp:
                        start_time = max(t1, t2)
                        if start_time <= tw_high:
                            cost = (problem_state['tugboat_alpha'][k1] * problem_state['tugboat_horsepower'][k1] * dur) + \
                                   (problem_state['tugboat_alpha'][k2] * problem_state['tugboat_horsepower'][k2] * dur)
                            insertion_options.append({'tugs': [k1, k2], 'start': start_time, 'cost': cost})

        # Sort options by cost
        insertion_options.sort(key=lambda x: x['cost'])
        
        if not insertion_options:
            continue
            
        # Regret is the difference between 2nd best and 1st best cost
        # If only one option exists, regret is a large value (must pick now)
        if len(insertion_options) >= 2:
            regret = insertion_options[1]['cost'] - insertion_options[0]['cost']
        else:
            regret = 5000.0  # High priority for tasks with only one feasible slot
            
        task_regrets.append({
            'task_id': task_id,
            'regret': regret,
            'best_option': insertion_options[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # Select task with the maximum regret
    target = max(task_regrets, key=lambda x: x['regret'])
    best = target['best_option']
    
    # Generate positions (for this heuristic, we always append for simplicity in regret calculation)
    # Append is a specific case of Insert at the end of the route
    positions = []
    for k in best['tugs']:
        positions.append(len(current_sol.routes[k]))

    operator = InsertTaskOperator(
        tugboat_ids=best['tugs'],
        task_id=target['task_id'],
        positions=positions,
        start_time=best['start']
    )
    
    return operator, algorithm_data
from src.problems.mtrsp.components import *
import math

def regret_insertion_k9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Regret-2 Insertion Heuristic: Prioritizes tasks that have a high opportunity cost 
    (the difference between the best and second-best insertion positions).
    """
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned:
        return None, algorithm_data

    task_regret_scores = []

    for task_id in unassigned:
        # Task parameters (1-indexed task_id maps to index task_id-1)
        min_hp = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        tw_low = problem_state['task_time_window_lower'][task_id - 1]
        tw_high = problem_state['task_time_window_upper'][task_id - 1]
        service_t = problem_state['task_service_time'][task_id - 1]
        
        insertion_options = []

        # Evaluate all possible tugboats for this task
        for k in range(problem_state['num_tugboats']):
            hp_k = problem_state['tugboat_horsepower'][k]
            route = current_sol.routes[k]
            
            # Try every position in the current route
            for pos in range(len(route) + 1):
                # Calculate arrival time at this position
                if pos == 0:
                    prev_loc = 0
                    prev_time = 0.0
                else:
                    prev_task = route[pos-1]
                    prev_loc = prev_task
                    prev_time = current_sol.task_start_times[prev_task] + problem_state['task_service_time'][prev_task-1]
                
                travel_key = f"{prev_loc}_{task_id}"
                arrival_time = prev_time + problem_state['time_matrix'].get(travel_key, problem_state['big_M'])
                start_time = max(arrival_time, tw_low)
                
                # Check Time Window and Horizon
                if start_time > tw_high or (start_time + service_t) > problem_state['planning_horizon']:
                    continue
                
                # Check Fuel (Simplified check: current + additional)
                # In a real scenario, we'd check the impact on the rest of the route, 
                # but here we focus on the incremental cost for Regret selection.
                fuel_cost = problem_state['tugboat_beta'][k] * hp_k * problem_state['time_matrix'].get(travel_key, 0)
                fuel_cost += problem_state['tugboat_alpha'][k] * hp_k * service_t
                
                if problem_state['get_tugboat_fuel_used'](k, current_sol) + fuel_cost > problem_state['tugboat_fuel_capacity'][k]:
                    continue
                
                insertion_options.append({
                    'tugboat_id': k,
                    'position': pos,
                    'start_time': start_time,
                    'cost': fuel_cost,
                    'hp': hp_k
                })

        # Filter for collaborative requirements
        # If task needs multiple tugs, we look for the best single or group (simplified to best single for this heuristic variation)
        valid_options = [opt for opt in insertion_options if opt['hp'] >= min_hp]
        
        if not valid_options:
            continue
            
        # Sort options by cost
        valid_options.sort(key=lambda x: x['cost'])
        
        best_cost = valid_options[0]['cost']
        second_best_cost = valid_options[1]['cost'] if len(valid_options) > 1 else best_cost + 5000 # Large penalty if no 2nd option
        
        regret = second_best_cost - best_cost
        task_regret_scores.append({
            'task_id': task_id,
            'regret': regret,
            'best_option': valid_options[0]
        })

    if not task_regret_scores:
        return None, algorithm_data

    # Select task with MAX regret
    task_regret_scores.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_regret_scores[0]
    opt = best_candidate['best_option']

    operator = InsertTaskOperator(
        tugboat_ids=[opt['tugboat_id']],
        task_id=best_candidate['task_id'],
        positions=[opt['position']],
        start_time=opt['start_time']
    )

    return operator, algorithm_data
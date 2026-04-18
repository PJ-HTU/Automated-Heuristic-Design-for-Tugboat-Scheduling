from src.problems.mtrsp.components import Solution, AppendTaskOperator
import math

def regret_based_insertion_v2p9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion heuristic for MTRSP.
    Prioritizes tasks where the cost difference between the best and second-best 
    feasible assignment is largest (highest opportunity cost).
    """
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state.get_unassigned_tasks(current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper function to find best valid tugboat combinations for a task
    def evaluate_task_options(task_id):
        options = []
        
        # Parameters for task
        min_hp = problem_state['task_min_horsepower'][task_id - 1]
        max_tugs = problem_state['task_max_tugs'][task_id - 1]
        tw_start = problem_state['task_time_window_lower'][task_id - 1]
        tw_end = problem_state['task_time_window_upper'][task_id - 1]
        service_duration = problem_state['task_service_time'][task_id - 1]
        
        # Identify all feasible tugboats for this task based on time and fuel
        feasible_tugs = []
        for k in range(problem_state['num_tugboats']):
            state = problem_state.get_tugboat_state(k, current_sol)
            arrival_time = problem_state.compute_arrival_time(k, task_id, current_sol)
            
            # Earliest possible start is max(arrival, time window start)
            start_time = max(arrival_time, tw_start)
            
            if start_time <= tw_end:
                # Check fuel (simplified check for travel + service)
                hp_k = problem_state['tugboat_horsepower'][k]
                alpha_k = problem_state['tugboat_alpha'][k]
                beta_k = problem_state['tugboat_beta'][k]
                
                # Travel time from current loc to task
                curr_loc = state['current_location']
                travel_key = f"{curr_loc}_{task_id}"
                t_travel = problem_state['time_matrix'].get(travel_key, 0)
                
                fuel_needed = (beta_k * hp_k * t_travel) + (alpha_k * hp_k * service_duration)
                fuel_used = problem_state.get_tugboat_fuel_used(k, current_sol)
                
                if fuel_used + fuel_needed <= problem_state['tugboat_fuel_capacity'][k]:
                    feasible_tugs.append({
                        'id': k,
                        'arrival': arrival_time,
                        'fuel_inc': fuel_needed,
                        'hp': hp_k
                    })
        
        # Sort feasible tugs by arrival time (heuristic for efficiency)
        feasible_tugs.sort(key=lambda x: x['arrival'])
        
        # Find combination of tugboats to satisfy HP requirement
        # Simple heuristic: take the first N cheapest/earliest tugs that satisfy HP
        current_hp = 0
        selected_tugs = []
        max_arrival = 0
        total_fuel = 0
        
        for tug in feasible_tugs:
            if len(selected_tugs) < max_tugs:
                selected_tugs.append(tug['id'])
                current_hp += tug['hp']
                max_arrival = max(max_arrival, tug['arrival'])
                total_fuel += tug['fuel_inc']
                
                if current_hp >= min_hp:
                    # Valid combination found
                    options.append({
                        'tugs': selected_tugs[:],
                        'start_time': max(max_arrival, tw_start),
                        'cost': total_fuel
                    })
                    # To find a "second best", we continue or vary the selection
                    # but for regret-2, we need distinct options.
                    # We clear and try starting from the second feasible tug.
                    break
        
        # Look for a second option by skipping the first tug used in option 1
        if len(feasible_tugs) > 1:
            second_hp = 0
            second_tugs = []
            second_max_arrival = 0
            second_fuel = 0
            for tug in feasible_tugs[1:]:
                if len(second_tugs) < max_tugs:
                    second_tugs.append(tug['id'])
                    second_hp += tug['hp']
                    second_max_arrival = max(second_max_arrival, tug['arrival'])
                    second_fuel += tug['fuel_inc']
                    if second_hp >= min_hp:
                        options.append({
                            'tugs': second_tugs[:],
                            'start_time': max(second_max_arrival, tw_start),
                            'cost': second_fuel
                        })
                        break
                        
        return options

    task_regrets = []
    for task_id in unassigned_tasks:
        options = evaluate_task_options(task_id)
        if not options:
            continue
        
        # Sort options by cost (fuel consumption)
        options.sort(key=lambda x: x['cost'])
        
        if len(options) >= 2:
            regret = options[1]['cost'] - options[0]['cost']
        else:
            # If only one option, regret is high to prioritize it (it's becoming critical)
            regret = 5000.0  # High constant
            
        task_regrets.append({
            'task_id': task_id,
            'regret': regret,
            'best_option': options[0]
        })

    if not task_regrets:
        return None, algorithm_data

    # Highest regret first
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    best_task = task_regrets[0]
    
    op = AppendTaskOperator(
        tugboat_ids=best_task['best_option']['tugs'],
        task_id=best_task['task_id'],
        start_time=best_task['best_option']['start_time']
    )
    
    return op, algorithm_data
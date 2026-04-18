import math
from typing import List, Dict, Union, Tuple
from src.problems.mtrsp.components import Solution, AppendTaskOperator, InsertTaskOperator

def regret_k_insertion_a8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator, None], dict]:
    """
    Implements a Regret-K Insertion heuristic. 
    Selects the task that has the largest difference between its second-best and best 
    insertion cost across all feasible tugboat combinations.
    """
    k_regret = kwargs.get('k_regret', 2)
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_start_times = problem_state['current_solution'].task_start_times
    
    task_candidates = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        h_min = problem_state['task_min_horsepower'][idx]
        gamma_s = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        t_s = problem_state['task_service_time'][idx]
        
        insertion_options = []

        # Find all feasible single or multi-tugboat assignments (simplified to subsets of size up to gamma_s)
        # To keep it efficient, we evaluate appending to the end of routes
        feasible_tugs = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            ready_time = max(arrival_time, a_s)
            
            if ready_time <= b_s:
                # Basic fuel check (simplified)
                fuel_capacity = problem_state['tugboat_fuel_capacity'][k]
                fuel_used = problem_state['get_tugboat_fuel_used'](k)
                if fuel_used < fuel_capacity:
                    feasible_tugs.append({
                        'id': k,
                        'ready_time': ready_time,
                        'hp': problem_state['tugboat_horsepower'][k],
                        'beta': problem_state['tugboat_beta'][k]
                    })

        # Try to find combinations of feasible tugboats to meet horsepower
        # Greedy combination selection for this task
        feasible_tugs.sort(key=lambda x: x['ready_time'])
        
        # Check subsets (Heuristic: combine fastest available tugboats)
        current_hp = 0
        selected_tugs = []
        max_ready = 0
        
        for tug in feasible_tugs:
            if len(selected_tugs) < gamma_s:
                selected_tugs.append(tug['id'])
                current_hp += tug['hp']
                max_ready = max(max_ready, tug['ready_time'])
                
                if current_hp >= h_min:
                    # Calculate cost (transit fuel increase)
                    total_transit_cost = 0
                    for t_id in selected_tugs:
                        state = problem_state['get_tugboat_state'](t_id)
                        loc_i = state['current_location']
                        key = f"{loc_i}_{task_id}"
                        dist_time = problem_state['time_matrix'].get(key, 1.0)
                        total_transit_cost += problem_state['tugboat_beta'][t_id] * problem_state['tugboat_horsepower'][t_id] * dist_time
                    
                    insertion_options.append({
                        'tugs': list(selected_tugs),
                        'start_time': max_ready,
                        'cost': total_transit_cost
                    })
                    # For Regret-K, we want multiple options. We continue to find more expensive ones.
                    if len(insertion_options) >= k_regret:
                        break

        if insertion_options:
            insertion_options.sort(key=lambda x: x['cost'])
            # Calculate Regret
            if len(insertion_options) >= k_regret:
                regret_value = insertion_options[k_regret-1]['cost'] - insertion_options[0]['cost']
            elif len(insertion_options) > 1:
                regret_value = insertion_options[-1]['cost'] - insertion_options[0]['cost']
            else:
                regret_value = 0 # Low priority if only one option or no competition
                
            task_candidates.append({
                'task_id': task_id,
                'best_option': insertion_options[0],
                'regret': regret_value
            })

    if not task_candidates:
        return None, algorithm_data

    # Selection: Task with MAX Regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_candidates[0]
    
    op = AppendTaskOperator(
        tugboat_ids=best_candidate['best_option']['tugs'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['best_option']['start_time']
    )

    return op, algorithm_data
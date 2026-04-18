from typing import List, Dict, Union, Tuple
import math
from src.problems.mtrsp.components import Solution, AppendTaskOperator

def regret_k_insertion_fixed_v2b8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, None], dict]:
    """
    Implements a robust Regret-K Insertion heuristic with strict feasibility checks.
    Ensures fuel capacity, time windows, planning horizon, and return-to-depot constraints.
    """
    k_regret = kwargs.get('k_regret', 2)
    get_unassigned = problem_state.get('get_unassigned_tasks')
    unassigned_tasks = get_unassigned() if get_unassigned else []
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    task_candidates = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        h_min = problem_state['task_min_horsepower'][idx]
        gamma_s = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        t_s = problem_state['task_service_time'][idx]
        
        # 1. Identify all tugboats that can individually reach this task within its time window and horizon
        feasible_tugs_for_task = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Travel to task
            travel_key = f"{curr_loc}_{task_id}"
            t_ij = time_matrix.get(travel_key, float('inf'))
            arrival_time = curr_time + t_ij
            ready_time = max(arrival_time, a_s)
            
            # Check if start time is within window
            if ready_time > b_s:
                continue
                
            # Check if task + return to depot is within horizon
            return_key = f"{task_id}_{num_tugboats + 1}" # Depot node is num_tasks + 1, but index-wise it is consistently handled
            # Note: num_tasks+1 is the standard depot return node index
            depot_node = problem_state['num_tasks'] + 1
            return_key = f"{task_id}_{depot_node}"
            t_return = time_matrix.get(return_key, 0.0)
            
            if ready_time + t_s + t_return > horizon:
                continue
            
            # Fuel check: current + travel + service + return
            hp_k = problem_state['tugboat_horsepower'][k]
            fuel_used_so_far = problem_state['get_tugboat_fuel_used'](k)
            
            # Additional fuel for this specific task assignment
            added_travel_fuel = problem_state['tugboat_beta'][k] * hp_k * t_ij
            added_service_fuel = problem_state['tugboat_alpha'][k] * hp_k * t_s
            added_return_fuel = problem_state['tugboat_beta'][k] * hp_k * t_return
            
            # Subtract previous return fuel if route wasn't empty (since we are extending, not returning yet)
            saved_fuel = 0
            if curr_loc != 0:
                old_return_key = f"{curr_loc}_{depot_node}"
                saved_fuel = problem_state['tugboat_beta'][k] * hp_k * time_matrix.get(old_return_key, 0.0)
            
            total_projected_fuel = fuel_used_so_far - saved_fuel + added_travel_fuel + added_service_fuel + added_return_fuel
            
            if total_projected_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                feasible_tugs_for_task.append({
                    'id': k,
                    'ready_time': ready_time,
                    'cost': added_travel_fuel + added_service_fuel, # Marginal cost
                    'hp': hp_k
                })

        # 2. Find the best combinations of tugboats for this task
        # We sort by ready_time to minimize start delay, then by cost
        feasible_tugs_for_task.sort(key=lambda x: (x['ready_time'], x['cost']))
        
        insertion_options = []
        # Simple heuristic: try to build a valid group by taking the best available tugboats
        # We can iterate through feasible tugs as 'anchors' to find different combinations
        for i in range(len(feasible_tugs_for_task)):
            selected_tugs = []
            current_hp = 0
            max_ready = 0
            total_cost = 0
            
            # Attempt to form a group starting with the i-th best tugboat
            for j in range(i, len(feasible_tugs_for_task)):
                tug = feasible_tugs_for_task[j]
                selected_tugs.append(tug['id'])
                current_hp += tug['hp']
                max_ready = max(max_ready, tug['ready_time'])
                total_cost += tug['cost']
                
                if current_hp >= h_min and len(selected_tugs) <= gamma_s:
                    insertion_options.append({
                        'tugs': list(selected_tugs),
                        'start_time': max_ready,
                        'cost': total_cost
                    })
                    break # Found a valid combination for this anchor
                if len(selected_tugs) >= gamma_s:
                    break
            
            if len(insertion_options) >= k_regret + 2: # Buffer for selection
                break

        # 3. Calculate Regret-K
        if insertion_options:
            insertion_options.sort(key=lambda x: x['cost'])
            best_cost = insertion_options[0]['cost']
            
            if len(insertion_options) >= k_regret:
                regret_value = insertion_options[k_regret-1]['cost'] - best_cost
            elif len(insertion_options) > 1:
                regret_value = insertion_options[-1]['cost'] - best_cost
            else:
                # If only one option, regret is the cost itself to prioritize difficult tasks
                # but lower than tasks with actual alternatives.
                regret_value = 0 
                
            task_candidates.append({
                'task_id': task_id,
                'best_option': insertion_options[0],
                'regret': regret_value
            })

    if not task_candidates:
        return None, algorithm_data

    # 4. Selection: Task with MAX Regret (most constrained task)
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_candidates[0]
    
    op = AppendTaskOperator(
        tugboat_ids=best_candidate['best_option']['tugs'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['best_option']['start_time']
    )

    return op, algorithm_data
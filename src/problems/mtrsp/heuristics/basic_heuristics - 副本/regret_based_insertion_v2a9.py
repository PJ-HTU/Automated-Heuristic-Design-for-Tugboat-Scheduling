from src.problems.mtrsp.components import *
import math

def regret_based_insertion_v2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Heuristic: Regret-2 Insertion.
    Strategy: For each unassigned task, calculate the insertion cost for all feasible tugboats.
    The 'regret' is the difference between the second-best and the best insertion cost.
    Tasks with the highest regret are selected first to prevent missing limited feasible windows.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    tugboat_horsepower = problem_state['tugboat_horsepower']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    beta = problem_state['tugboat_beta']
    alpha = problem_state['tugboat_alpha']
    
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel_used = problem_state.get('get_tugboat_fuel_used')
    
    task_regrets = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Candidate tugboats: those that can contribute to this task
        insertion_costs = []
        for k in range(num_tugboats):
            # Calculate arrival and earliest start
            arrival_time = compute_arrival_time(k, task_id)
            start_time = max(arrival_time, task_tw_lower[idx])
            
            # Basic Feasibility Check
            if start_time > task_tw_upper[idx]:
                continue
            
            # Fuel check (simplified estimate: current + travel + service)
            current_fuel = get_tugboat_fuel_used(k)
            t_state = get_tugboat_state(k)
            loc_i = t_state['current_location']
            travel_time = problem_state['time_matrix'].get(f"{loc_i}_{task_id}", 1e6)
            
            added_fuel = (beta[k] * tugboat_horsepower[k] * travel_time) + \
                         (alpha[k] * tugboat_horsepower[k] * task_service_time[idx])
            
            if current_fuel + added_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue
                
            # Cost metric: Added fuel + bias for earlier start
            cost = added_fuel + (start_time * 10.0)
            insertion_costs.append((k, cost, start_time))
        
        # Sort by cost to find best and second best
        insertion_costs.sort(key=lambda x: x[1])
        
        if not insertion_costs:
            continue
            
        # Regret-2 Calculation
        best_k, best_cost, best_start = insertion_costs[0]
        if len(insertion_costs) >= 2:
            regret = insertion_costs[1][1] - best_cost
        else:
            # If only one tugboat can do it, regret is high (urgent)
            regret = 5000.0 
            
        task_regrets.append({
            'task_id': task_id,
            'regret': regret,
            'best_tugboat': best_k,
            'best_start': best_start,
            'hp_contrib': tugboat_horsepower[best_k]
        })

    if not task_regrets:
        return None, algorithm_data

    # Selection: Task with MAX regret
    task_regrets.sort(key=lambda x: x['regret'], reverse=True)
    target = task_regrets[0]
    
    # Check if collaborative help is needed for the chosen task
    final_tugboats = [target['best_tugboat']]
    current_hp = target['hp_contrib']
    t_idx = target['task_id'] - 1
    
    if current_hp < task_min_hp[t_idx] and task_max_tugs[t_idx] > 1:
        # Simple greedy search for additional tugs to meet HP
        available_others = []
        for k in range(num_tugboats):
            if k == target['best_tugboat']: continue
            arr = compute_arrival_time(k, target['task_id'])
            if max(arr, task_tw_lower[t_idx]) <= task_tw_upper[t_idx]:
                available_others.append((k, tugboat_horsepower[k]))
        
        available_others.sort(key=lambda x: x[1], reverse=True)
        for k_id, hp in available_others:
            if current_hp >= task_min_hp[t_idx] or len(final_tugboats) >= task_max_tugs[t_idx]:
                break
            final_tugboats.append(k_id)
            current_hp += hp

    # If even with collaboration we can't meet HP, we try to append what we have or skip
    if current_hp < task_min_hp[t_idx]:
        # Log failure in algorithm_data and try next if possible
        return None, algorithm_data

    # Use AppendTaskOperator to add to the end of selected tugboat routes
    operator = AppendTaskOperator(
        tugboat_ids=final_tugboats,
        task_id=target['task_id'],
        start_time=target['best_start']
    )

    return operator, algorithm_data
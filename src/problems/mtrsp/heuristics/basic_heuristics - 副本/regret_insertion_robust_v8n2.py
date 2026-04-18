from src.problems.mtrsp.components import *
import math

def regret_insertion_robust_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Heuristic: Robust Regret-2 Insertion.
    
    Fixes feasibility by:
    1. Synchronizing start times for all collaborative tugboats.
    2. Including return-to-depot fuel and time in feasibility checks.
    3. Ensuring HP and Tug-count constraints are strictly met for the whole group.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    num_tasks = problem_state['num_tasks']
    depot_end_node = str(num_tasks + 1)

    get_tugboat_state = problem_state.get('get_tugboat_state')
    get_tugboat_fuel_used = problem_state.get('get_tugboat_fuel_used')
    compute_arrival_time = problem_state.get('compute_arrival_time')

    task_candidates = []

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        
        # 1. Identify all tugboats that can feasibly reach this task within its time window
        # and have enough fuel to perform service AND return to depot.
        feasible_tugs = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, task_id)
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Time Window and Horizon Check (Task + Return to Depot)
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            finish_time = earliest_start + task_service_time[t_idx]
            time_to_depot = time_matrix.get(f"{task_id}_{depot_end_node}", 0.0)
            if finish_time + time_to_depot > horizon:
                continue
                
            # Fuel Check (Current + Travel to Task + Service + Travel to Depot)
            t_state = get_tugboat_state(k)
            loc_i = t_state['current_location']
            travel_in = time_matrix.get(f"{loc_i}_{task_id}", 0.0)
            
            fuel_current = get_tugboat_fuel_used(k)
            fuel_travel_in = beta[k] * tug_hp[k] * travel_in
            fuel_service = alpha[k] * tug_hp[k] * task_service_time[t_idx]
            fuel_travel_out = beta[k] * tug_hp[k] * time_to_depot
            
            if fuel_current + fuel_travel_in + fuel_service + fuel_travel_out > fuel_cap[k]:
                continue
            
            # Marginal cost: fuel spent for this specific task assignment
            marginal_fuel = fuel_travel_in + fuel_service
            feasible_tugs.append({
                'k': k,
                'arrival': arrival_time,
                'cost': marginal_fuel + (earliest_start * 5.0), # Small bias for earlier tasks
                'hp': tug_hp[k]
            })
        
        if not feasible_tugs:
            continue

        # 2. Try to form a valid group for this task (Greedy group formation)
        feasible_tugs.sort(key=lambda x: x['cost'])
        
        # We evaluate the "best" possible group for this task to compute regret
        # To simplify regret, we look at the best tugboat's cost, but ensure a group is possible
        best_group = []
        accumulated_hp = 0.0
        max_arrival = 0.0
        
        for tug_info in feasible_tugs:
            if len(best_group) < task_max_tugs[t_idx]:
                best_group.append(tug_info['k'])
                accumulated_hp += tug_info['hp']
                max_arrival = max(max_arrival, tug_info['arrival'])
                if accumulated_hp >= task_min_hp[t_idx]:
                    break
        
        if accumulated_hp < task_min_hp[t_idx]:
            continue # Task impossible with current tugboat availability

        # Regret is based on the best single-tugboat cost (if multiple needed, the primary tugboat)
        best_cost = feasible_tugs[0]['cost']
        second_best_cost = feasible_tugs[1]['cost'] if len(feasible_tugs) > 1 else best_cost + 2000.0
        regret = second_best_cost - best_cost

        task_candidates.append({
            'task_id': task_id,
            'regret': regret,
            'tugboats': best_group,
            'start_time': max(max_arrival, task_tw_lower[t_idx])
        })

    if not task_candidates:
        return None, algorithm_data

    # 3. Select task with highest regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_candidates[0]

    # Double check start time logic for the final operator
    # The start time must be the maximum of all assigned tugboats' arrivals
    actual_max_arrival = 0.0
    for k_id in best_candidate['tugboats']:
        arr = compute_arrival_time(k_id, best_candidate['task_id'])
        actual_max_arrival = max(actual_max_arrival, arr)
    
    final_start_time = max(actual_max_arrival, task_tw_lower[best_candidate['task_id']-1])

    return AppendTaskOperator(
        tugboat_ids=best_candidate['tugboats'],
        task_id=best_candidate['task_id'],
        start_time=final_start_time
    ), algorithm_data
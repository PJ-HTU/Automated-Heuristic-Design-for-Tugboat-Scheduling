from src.problems.mtrsp.components import *
import math

def regret_two_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    Implements a Regret-2 Insertion heuristic.
    Selects the unassigned task that has the largest difference between its 
    best insertion cost and second-best insertion cost across all tugboat combinations.
    """
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_start_times = problem_state['current_solution'].task_start_times
    
    # Pre-calculate tugboat states to save computation
    tug_states = []
    for k in range(num_tugboats):
        tug_states.append(problem_state['get_tugboat_state'](k))

    task_regret_scores = []

    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_low = problem_state['task_time_window_lower'][idx]
        tw_high = problem_state['task_time_window_upper'][idx]
        service_t = problem_state['task_service_time'][idx]
        
        feasible_insertions = []

        # Evaluate individual tugboats (simplifying collaborative logic for the heuristic step)
        for k in range(num_tugboats):
            # Check Horsepower (Solo)
            if problem_state['tugboat_horsepower'][k] < min_hp:
                continue
                
            # Time Feasibility
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            start_time = max(arrival_time, tw_low)
            
            if start_time > tw_high:
                continue
            
            if start_time + service_t > problem_state['planning_horizon']:
                continue

            # Fuel Feasibility (Approximation for performance)
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            # Estimated additional fuel: travel to task + service + return to depot (roughly)
            # We use a simple delta based on arrival time and horsepower
            added_fuel = (problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * service_t)
            if fuel_used + added_fuel > problem_state['tugboat_fuel_capacity'][k]:
                continue

            # Cost = transit time (proxy for fuel and efficiency)
            insertion_cost = start_time - tug_states[k]['current_time']
            feasible_insertions.append({
                'tug_ids': [k],
                'cost': insertion_cost,
                'start_time': start_time
            })

        # Sort insertions by cost
        feasible_insertions.sort(key=lambda x: x['cost'])

        if not feasible_insertions:
            continue
        
        if len(feasible_insertions) >= 2:
            regret = feasible_insertions[1]['cost'] - feasible_insertions[0]['cost']
        else:
            # If only one feasible option, assign a high regret to prioritize it
            regret = feasible_insertions[0]['cost'] + 10.0 

        task_regret_scores.append({
            'task_id': task_id,
            'regret': regret,
            'best_insertion': feasible_insertions[0]
        })

    if not task_regret_scores:
        return None, algorithm_data

    # Pick task with maximum regret
    best_candidate = max(task_regret_scores, key=lambda x: x['regret'])
    
    task_to_insert = best_candidate['task_id']
    insertion_info = best_candidate['best_insertion']
    
    # Determine position (Append to the end of the selected tugboat's route)
    tug_id = insertion_info['tug_ids'][0]
    pos = tug_states[tug_id]['num_tasks_assigned']

    operator = InsertTaskOperator(
        tugboat_ids=tug_id,
        task_id=task_to_insert,
        positions=pos,
        start_time=insertion_info['start_time']
    )

    return operator, algorithm_data
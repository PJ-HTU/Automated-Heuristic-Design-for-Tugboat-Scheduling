from src.problems.mtrsp.components import Solution, AppendTaskOperator
import numpy as np

def regret_insertion_k2_f9a1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a Regret-2 Insertion Heuristic.
    Strategy: For each unassigned task, calculate the insertion cost for all feasible tugboat/combination options.
    The 'regret' is the difference between the second-best cost and the best cost.
    The task with the highest regret is selected and assigned to its best position.
    """
    # 1. Initialization
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    tugboat_hp = problem_state['tugboat_horsepower']
    
    # Extract helper functions
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    task_candidates = []

    # 2. Evaluate Regret for each unassigned task
    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        early_time = problem_state['task_time_window_lower'][idx]
        late_time = problem_state['task_time_window_upper'][idx]
        duration = problem_state['task_service_time'][idx]
        
        # Find feasible single or simple combinations (Limiting to single/pairs for efficiency in this heuristic)
        feasible_options = []
        
        # Check all tugboats individually
        for k in range(num_tugboats):
            if tugboat_hp[k] >= min_hp:
                arr_time = compute_arrival_time(k, task_id)
                start_time = max(arr_time, early_time)
                
                if start_time <= late_time:
                    # Calculate incremental fuel cost (transit only, service is fixed if task is done)
                    state = get_tugboat_state(k)
                    loc_i = state['current_location']
                    dist_key = f"{loc_i}_{task_id}"
                    t_ij = problem_state['time_matrix'].get(dist_key, 1e6)
                    cost = problem_state['tugboat_beta'][k] * tugboat_hp[k] * t_ij
                    feasible_options.append({'tugs': [k], 'start': start_time, 'cost': cost})

        # Check pairs if single tugboats weren't enough or if max_tugs > 1
        if max_tugs >= 2:
            for k1 in range(num_tugboats):
                for k2 in range(k1 + 1, num_tugboats):
                    if tugboat_hp[k1] + tugboat_hp[k2] >= min_hp:
                        arr1 = compute_arrival_time(k1, task_id)
                        arr2 = compute_arrival_time(k2, task_id)
                        start_time = max(arr1, arr2, early_time)
                        
                        if start_time <= late_time:
                            t1 = problem_state['time_matrix'].get(f"{get_tugboat_state(k1)['current_location']}_{task_id}", 1e6)
                            t2 = problem_state['time_matrix'].get(f"{get_tugboat_state(k2)['current_location']}_{task_id}", 1e6)
                            cost = (problem_state['tugboat_beta'][k1] * tugboat_hp[k1] * t1 + 
                                    problem_state['tugboat_beta'][k2] * tugboat_hp[k2] * t2)
                            feasible_options.append({'tugs': [k1, k2], 'start': start_time, 'cost': cost})

        if not feasible_options:
            continue

        # Sort options by cost to find best and second best
        feasible_options.sort(key=lambda x: x['cost'])
        
        best_opt = feasible_options[0]
        # Regret-2: Difference between 2nd best and 1st best. If no 2nd best, use a high penalty.
        regret_value = (feasible_options[1]['cost'] - best_opt['cost']) if len(feasible_options) > 1 else 5000.0
        
        task_candidates.append({
            'task_id': task_id,
            'regret': regret_value,
            'best_option': best_opt
        })

    if not task_candidates:
        return None, algorithm_data

    # 3. Choose task with HIGHEST regret
    task_candidates.sort(key=lambda x: x['regret'], reverse=True)
    best_candidate = task_candidates[0]
    
    # 4. Create Operator
    target_task = best_candidate['task_id']
    target_tugs = best_candidate['best_option']['tugs']
    target_start = best_candidate['best_option']['start']
    
    operator = AppendTaskOperator(
        tugboat_ids=target_tugs,
        task_id=target_task,
        start_time=target_start
    )

    return operator, algorithm_data
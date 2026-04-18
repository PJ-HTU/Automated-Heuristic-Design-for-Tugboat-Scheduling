from src.problems.mtrsp.components import *
import numpy as np

def synergy_greedy_regret_v7x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 characteristics: Low differentiation suggests a need for a more global 
    look-ahead strategy that considers 'synergy' between tugboats for collaborative tasks.
    
    This heuristic uses a modified 2-regret look-ahead to pick the most 'urgent' task,
    specifically weighting the horsepower efficiency to ensure high-capacity tugboats 
    aren't wasted on small tasks.
    """
    
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    task_scores = []
    
    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        t_s = problem_state['task_service_time'][idx]
        
        # Calculate feasible insertion options for this task
        feasible_options = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k, current_sol)
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            start_time = max(arrival_time, a_s)
            
            if start_time <= b_s and start_time + t_s <= problem_state['planning_horizon']:
                # Calculate incremental fuel (Transit + Service)
                hp_k = problem_state['tugboat_horsepower'][k]
                
                # Transit fuel from current location
                loc_curr = state['current_location']
                dist_key = f"{loc_curr}_{task_id}"
                transit_time = problem_state['time_matrix'].get(dist_key, 1e6)
                transit_fuel = transit_time * problem_state['tugboat_beta'][k] * hp_k
                
                # Service fuel
                service_fuel = t_s * problem_state['tugboat_alpha'][k] * hp_k
                
                feasible_options.append({
                    'tug_id': k,
                    'start_time': start_time,
                    'cost': transit_fuel + service_fuel,
                    'hp': hp_k
                })
        
        if not feasible_options:
            continue

        # For tasks requiring multiple tugs or high HP, we need to find the best combination
        # Simplified: Sort tugboats by arrival cost and check HP coverage
        feasible_options.sort(key=lambda x: x['cost'])
        
        # Greedy combination for this task
        selected_tugs = []
        current_hp = 0
        total_task_cost = 0
        latest_start = 0
        
        for opt in feasible_options:
            selected_tugs.append(opt['tug_id'])
            current_hp += opt['hp']
            total_task_cost += opt['cost']
            latest_start = max(latest_start, opt['start_time'])
            
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
                break
        
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
            # Regret calculation: find the 2nd best combination cost (heuristic proxy)
            # We use a simple multiplier on the cost of the next best tugboat as a regret proxy
            regret = 0
            if len(feasible_options) > len(selected_tugs):
                regret = feasible_options[len(selected_tugs)]['cost'] - feasible_options[0]['cost']
            
            # Instance #31 Efficiency factor: prioritize tasks that use tugboats closest to their HP limit
            hp_efficiency = min_hp_req / current_hp if current_hp > 0 else 0
            
            # Score: High regret and high efficiency tasks first
            score = regret * 1.5 + (hp_efficiency * 500) - (total_task_cost * 0.01)
            
            task_scores.append({
                'task_id': task_id,
                'tug_ids': selected_tugs,
                'start_time': latest_start,
                'score': score
            })

    if not task_scores:
        return None, algorithm_data

    # Pick the task with the highest score (highest regret/priority)
    best_candidate = max(task_scores, key=lambda x: x['score'])
    
    operator = AppendTaskOperator(
        tugboat_ids=best_candidate['tug_ids'],
        task_id=best_candidate['task_id'],
        start_time=best_candidate['start_time']
    )
    
    return operator, algorithm_data
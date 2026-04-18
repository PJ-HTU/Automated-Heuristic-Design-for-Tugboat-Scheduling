from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def regret_collaborative_dispatcher_m2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator, None], dict]:
    """
    Regret-based Collaborative Dispatcher (RCD).
    
    This heuristic selects tasks based on a combination of 'Earliest Start Time' and 
    'Feasibility Regret'. It prioritizes tasks that have limited options for 
    tugboat assignments and uses a 'Best-Fit' HP logic to preserve high-capacity vessels.
    """
    
    # 1. Extract environment and state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    
    planning_horizon = problem_state['planning_horizon']
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Pre-calculate Tugboat Availability
    tug_states = []
    for k in range(num_tugboats):
        state = get_tugboat_state(k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'hp': tug_hp[k],
            'fuel_used': get_fuel_used(k)
        })

    task_candidates = []

    # 3. Evaluate each unassigned task
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs_for_task = []
        for tug in tug_states:
            k_id = tug['id']
            arrival_time = compute_arrival(k_id, task_id)
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Basic Time Feasibility
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            finish_time = earliest_start + duration
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
                
            # Fuel Feasibility Check
            curr_loc = tug['loc']
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            # Estimate fuel: current + travel + service + return
            # (Simplification: assume return to depot after this task)
            if curr_loc == 0:
                proj_total_fuel = travel_fuel + service_fuel + return_fuel
            else:
                old_ret_dist = time_matrix.get(f"{curr_loc}_{num_tasks+1}", 0.0)
                old_ret_fuel = old_ret_dist * tug_beta[k_id] * tug_hp[k_id]
                proj_total_fuel = tug['fuel_used'] - old_ret_fuel + travel_fuel + service_fuel + return_fuel
                
            if proj_total_fuel <= tug_fuel_cap[k_id]:
                feasible_tugs_for_task.append({
                    'id': k_id,
                    'arrival': arrival_time,
                    'hp': tug_hp[k_id],
                    'travel': travel_time,
                    'start': earliest_start
                })

        if not feasible_tugs_for_task:
            continue

        # 4. Collaborative Group Selection (Best-Fit HP)
        # Sort by start time first, then by HP (ascending) to use smaller tugs first
        feasible_tugs_for_task.sort(key=lambda x: (x['start'], x['hp']))
        
        selected_tugs = []
        acc_hp = 0.0
        latest_start = 0.0
        
        for t_info in feasible_tugs_for_task:
            selected_tugs.append(t_info['id'])
            acc_hp += t_info['hp']
            latest_start = max(latest_start, t_info['start'])
            if acc_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
        
        if acc_hp >= req_hp:
            # Calculate a "Priority Score"
            # Low score = higher priority
            # Factors: Earliest Start, HP Waste, and Time Window Urgency
            hp_waste = (acc_hp - req_hp) / req_hp if req_hp > 0 else 0
            urgency = (task_tw_upper[t_idx] - latest_start) / planning_horizon
            
            # Score balances: [When it starts] + [How much HP we waste] + [Remaining Slack]
            priority_score = (latest_start * 1.5) + (hp_waste * 10.0) + (urgency * 5.0)
            
            task_candidates.append({
                'task_id': task_id,
                'tugs': selected_tugs,
                'start_time': latest_start,
                'score': priority_score
            })

    # 5. Return the best candidate found
    if not task_candidates:
        return None, algorithm_data

    # Pick the task with the minimum priority score
    task_candidates.sort(key=lambda x: x['score'])
    best = task_candidates[0]
    
    return AppendTaskOperator(
        tugboat_ids=best['tugs'], 
        task_id=best['task_id'], 
        start_time=best['start_time']
    ), algorithm_data
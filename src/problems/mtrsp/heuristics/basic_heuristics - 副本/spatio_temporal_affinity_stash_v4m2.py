from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def spatio_temporal_affinity_stash_v4m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    STASH: Spatio-Temporal Affinity and Slack-based Heuristic.
    
    Strategy:
    1. Evaluates 'Temporal Slack' - identifying tasks that must be started soon or they become infeasible.
    2. Uses 'Horsepower Efficiency' - matching tugboats to tasks to minimize HP wastage.
    3. Incorporates 'Spatial Regret' - prioritizing tasks that are geographically isolated.
    """
    
    # 1. Extraction of parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Helper functions
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned = get_unassigned()
    if not unassigned:
        return None, algorithm_data

    # 3. Analyze Task Urgency and Spatial Isolation (Regret)
    task_metrics = {}
    for tid in unassigned:
        idx = tid - 1
        # Spatial Isolation: How far is this task from others?
        distances = []
        for other_id in unassigned:
            if tid != other_id:
                d = time_matrix.get(f"{tid}_{other_id}", planning_horizon)
                distances.append(d)
        avg_dist = np.mean(distances) if distances else planning_horizon / 2
        
        # Static Urgency
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        task_metrics[tid] = {
            'isolation': avg_dist,
            'urgency_limit': task_tw_upper[idx],
            'window_width': window_width
        }

    # 4. Evaluate Feasible Tugboat-Task Assignments
    scored_options = []
    
    for tid in unassigned:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for kid in range(num_tugboats):
            arr_time = compute_arrival(kid, tid)
            # Basic window check
            if arr_time > task_tw_upper[t_idx]:
                continue
            
            # Completion and Return check
            start_time = max(arr_time, task_tw_lower[t_idx])
            finish_time = start_time + task_duration[t_idx]
            return_key = f"{tid}_{num_tasks + 1}"
            return_time = time_matrix.get(return_key, 0)
            
            if finish_time + return_time > planning_horizon:
                continue
                
            # Fuel check
            state = get_tugboat_state(kid)
            loc_from = state['current_location']
            travel_key = f"{loc_from}_{tid}" if loc_from != 0 else f"0_{tid}"
            travel_time = time_matrix.get(travel_key, 0)
            
            fuel_needed = (tug_alpha[kid] * tug_hp[kid] * task_duration[t_idx] +
                           tug_beta[kid] * tug_hp[kid] * (travel_time + return_time))
            
            if get_fuel_used(kid) + fuel_needed <= tug_fuel_cap[kid]:
                feasible_tugs.append({
                    'id': kid,
                    'arrival': arr_time,
                    'hp': tug_hp[kid],
                    'travel': travel_time,
                    'fuel_efficiency': tug_alpha[kid] + tug_beta[kid]
                })
        
        if not feasible_tugs:
            continue
            
        # 5. Greedy Fleet Selection for this task
        # Sort tugboats by a combination of arrival time and HP fit (minimize waste)
        # We prefer tugboats that arrive early but don't exceed the HP requirement massively
        feasible_tugs.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_t:
                    # Calculate Scores
                    actual_start = max(latest_arrival, task_tw_lower[t_idx])
                    slack = task_tw_upper[t_idx] - actual_start
                    hp_waste_ratio = current_hp / req_hp if req_hp > 0 else 1.0
                    
                    # STASH Priority Score:
                    # Lower score is better.
                    # We want: Low Slack (Urgent), Low HP waste, High Isolation (serve remote tasks early)
                    priority_score = (slack * 0.6) + (hp_waste_ratio * 2.0) - (task_metrics[tid]['isolation'] * 0.1)
                    
                    scored_options.append({
                        'tugs': selected_tugs,
                        'tid': tid,
                        'start_time': float(actual_start),
                        'score': priority_score
                    })
                break

    # 6. Return the best found operator
    if scored_options:
        # Sort by the priority score calculated
        scored_options.sort(key=lambda x: x['score'])
        best = scored_options[0]
        return AppendTaskOperator(
            tugboat_ids=best['tugs'],
            task_id=best['tid'],
            start_time=best['start_time']
        ), algorithm_data

    return None, algorithm_data
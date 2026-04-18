from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def high_density_cluster_matching_z7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[InsertTaskOperator, AppendTaskOperator], dict]:
    """
    A specialized heuristic designed for instances with low differentiation (like Instance #44).
    This heuristic focuses on 'Tight Spatio-Temporal Clustering'. 
    It identifies tasks that are not only close in time windows but also geographically 
    proximate, then attempts to assign the most 'fuel-efficient' tugboat that satisfies 
    horsepower requirements with minimal slack.
    
    Strategy:
    1. Identify all unassigned tasks.
    2. Score tasks based on urgency (time window upper bound) and spatial density.
    3. For the best task, find a set of tugboats that can satisfy the horsepower requirement 
       while minimizing the 'Service-to-Transit' fuel ratio.
    4. Use AppendTaskOperator to maintain simple route structures which often perform better 
       in tight time-window scenarios.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    
    unassigned = get_unassigned_tasks()
    
    if not unassigned:
        return None, algorithm_data

    # 1. Task Selection: Prioritize by urgency and geographical centrality
    # For Instance 44, tasks often cluster. We calculate a 'priority score'.
    task_scores = []
    for t_id in unassigned:
        idx = t_id - 1
        urgency = task_tw_upper[idx]
        # Geographic density: average travel time to other unassigned tasks
        geo_sum = 0
        count = 0
        for other_id in unassigned:
            if t_id != other_id:
                key = f"{t_id}_{other_id}"
                if key in time_matrix:
                    geo_sum += time_matrix[key]
                    count += 1
        avg_geo = geo_sum / count if count > 0 else 0
        
        # Score: Lower is better (earlier deadline and more central)
        score = urgency * 0.7 + avg_geo * 0.3
        task_scores.append((t_id, score))
    
    task_scores.sort(key=lambda x: x[1])
    
    # 2. Tugboat Selection: Find the most efficient combination for the top tasks
    for target_task_id, _ in task_scores:
        t_idx = target_task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        feasible_tugboats = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, target_task_id)
            # Check time window feasibility
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            if start_time <= task_tw_upper[t_idx]:
                # Calculate potential fuel efficiency (HP * transit time)
                state = get_tugboat_state(k)
                curr_loc = state['current_location']
                travel_key = f"{curr_loc}_{target_task_id}"
                transit_time = time_matrix.get(travel_key, 0)
                
                # Efficiency metric: lower is better
                efficiency = tugboat_hp[k] * transit_time
                feasible_tugboats.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tugboat_hp[k],
                    'efficiency': efficiency
                })
        
        if not feasible_tugboats:
            continue
            
        # Sort tugboats by efficiency (cheapest transit first)
        feasible_tugboats.sort(key=lambda x: x['efficiency'])
        
        # Greedily pick tugboats until HP requirement is met
        selected_tugs = []
        current_hp = 0
        latest_start = 0
        
        for tug in feasible_tugboats:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_start = max(latest_start, tug['start_time'])
            
            if current_hp >= min_hp_needed:
                break
        
        # Check if selection is valid
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Re-check feasibility for all selected tugs at the synchronized start time
            # (In MTRSP, all tugboats serving a collaborative task must start together)
            all_can_make_it = True
            for k_id in selected_tugs:
                if compute_arrival_time(k_id, target_task_id) > latest_start:
                    all_can_make_it = False
                    break
            
            if all_can_make_it:
                # Success: Return Append operator for the selected group
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task_id,
                    start_time=latest_start
                ), algorithm_data

    # If no complex assignment found, return None to let other heuristics try
    return None, algorithm_data
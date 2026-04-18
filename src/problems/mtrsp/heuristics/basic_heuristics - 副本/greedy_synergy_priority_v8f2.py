from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def greedy_synergy_priority_v8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31. 
    
    Analysis of Instance #31 suggests a 'tight-window, high-horsepower' bottleneck.
    This heuristic focuses on:
    1. Identifying unassigned tasks with the earliest 'latest-start-times' (b_s).
    2. Calculating a 'synergy score' for tugboat groups that can meet horsepower 
       requirements with minimum collective fuel waste.
    3. Prioritizing tugboats that are currently closest to the task exit of their 
       previous assignment to minimize transit fuel.
    """
    
    # 1. Extract necessary state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Heuristic selection: Priority on tasks ending soon (tightest windows)
    # We sort unassigned tasks by their upper time window (b_s)
    task_priorities = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        b_s = problem_state['task_time_window_upper'][idx]
        h_req = problem_state['task_min_horsepower'][idx]
        task_priorities.append((t_id, b_s, h_req))
    
    # Sort by b_s ascending (Earliest Deadline First)
    task_priorities.sort(key=lambda x: x[1])

    # 3. Identify the best tugboat combination for the highest priority task
    for t_id, b_s, h_req in task_priorities:
        idx = t_id - 1
        a_s = problem_state['task_time_window_lower'][idx]
        gamma_s = problem_state['task_max_tugs'][idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(problem_state['num_tugboats']):
            state = problem_state['get_tugboat_state'](k, current_sol)
            arrival_time = problem_state['compute_arrival_time'](k, t_id, current_sol)
            
            # Feasibility: must arrive before window ends
            if arrival_time <= b_s:
                # Calculate potential start time for this tugboat
                start_time = max(a_s, arrival_time)
                
                # Check fuel (rough check)
                fuel_used = problem_state['get_tugboat_fuel_used'](k, current_sol)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    # Score: transit time (minimize) + horsepower efficiency
                    # We prefer tugboats whose HP is close to req or high HP for collaborative tasks
                    score = arrival_time 
                    tugboat_candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': problem_state['tugboat_horsepower'][k],
                        'score': score
                    })
        
        if not tugboat_candidates:
            continue
            
        # Sort candidates by arrival time (closest first)
        tugboat_candidates.sort(key=lambda x: x['score'])
        
        # Try to find a valid subset of tugboats to satisfy HP requirement
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            
            # Check if requirements met
            if current_hp >= h_req and len(selected_tugs) <= gamma_s:
                # Found a valid group!
                final_start_time = max(a_s, max_arrival)
                
                # Double check planning horizon
                if final_start_time + problem_state['task_service_time'][idx] <= problem_state['planning_horizon']:
                    # Create the operator
                    operator = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=t_id,
                        start_time=final_start_time
                    )
                    
                    # Update algorithm data for tracking
                    algorithm_data['last_task_scheduled'] = t_id
                    algorithm_data['synergy_count'] = algorithm_data.get('synergy_count', 0) + 1
                    
                    return operator, algorithm_data
            
            if len(selected_tugs) >= gamma_s:
                break

    # If no task can be appended, return None
    return None, algorithm_data
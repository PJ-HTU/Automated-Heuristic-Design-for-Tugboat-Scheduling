from src.problems.mtrsp.components import *
import numpy as np
import random

def synergistic_greedy_insertion_x9v2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[InsertTaskOperator, dict]:
    """
    A specialized heuristic designed for instances with low differentiation (like #31).
    This heuristic focuses on 'Synergistic Matching': 
    1. It prioritizes unassigned tasks based on a composite score of urgency (time window start) 
       and local density (proximity to other tasks).
    2. It evaluates collaborative assignments by looking for tugboat pairs that minimize 
       the 'idle gap' - the time between the current tugboat availability and task start.
    3. It uses a 'look-ahead' fuel efficiency check to preserve capacity for future tasks.
    """
    
    # 1. Extract state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state.get_unassigned_tasks(current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract input data for scoring
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']

    # 3. Rank unassigned tasks by a "Synergy Score"
    # Score = (Lower Time Window) + (Service Duration * 0.5) - (Horsepower Requirement / Total HP)
    scored_tasks = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        urgency = task_tw_lower[idx]
        workload = task_service_time[idx]
        hp_req = task_min_hp[idx]
        # We prefer earlier tasks with manageable HP requirements to build efficient routes
        score = urgency + (workload * 0.2) + (hp_req / sum(tugboat_hp) * 10.0)
        scored_tasks.append((t_id, score))
    
    # Sort by score ascending (earliest/easiest first)
    scored_tasks.sort(key=lambda x: x[1])

    # 4. Try to find the best insertion for the top-priority tasks
    for task_id, _ in scored_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        tw_start = task_tw_lower[idx]
        tw_end = task_tw_upper[idx]
        
        # Determine tugboat candidates and their arrival times
        tug_candidates = []
        for k in range(num_tugboats):
            state = problem_state.get_tugboat_state(k, current_sol)
            arrival_time = problem_state.compute_arrival_time(k, task_id, current_sol)
            
            # Feasibility check: Can tugboat reach before time window ends?
            if arrival_time <= tw_end:
                # Calculate fuel margin
                fuel_used = problem_state.get_tugboat_fuel_used(k, current_sol)
                fuel_cap = problem_state['tugboat_fuel_capacity'][k]
                if fuel_used < fuel_cap * 0.95: # Safety margin
                    tug_candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tugboat_hp[k],
                        'idle_wait': max(0, tw_start - arrival_time)
                    })
        
        if not tug_candidates:
            continue

        # Try to find a subset of tugboats that satisfy HP requirement with minimum total 'waste'
        # Waste = idle wait + horsepower over-provisioning
        tug_candidates.sort(key=lambda x: (x['idle_wait'], x['arrival']))
        
        selected_tugs = []
        current_hp = 0.0
        
        for tug in tug_candidates:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs:
                break
        
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs:
            # Found a valid group!
            tug_ids = [t['id'] for t in selected_tugs]
            
            # Start time is the maximum of (earliest arrival among assigned tugs) and (task window start)
            # However, for consistency, all assigned tugs must be there
            latest_arrival = max(t['arrival'] for t in selected_tugs)
            actual_start_time = max(tw_start, latest_arrival)
            
            if actual_start_time <= tw_end:
                # Use InsertTaskOperator to append at the end of current routes
                # (Position = current route length)
                positions = []
                for k in tug_ids:
                    state = problem_state.get_tugboat_state(k, current_sol)
                    positions.append(state['num_tasks_assigned'])
                
                # Update algorithm_data with tracking info
                if 'specialized_hits' not in algorithm_data:
                    algorithm_data['specialized_hits'] = 0
                algorithm_data['specialized_hits'] += 1
                
                return InsertTaskOperator(
                    tugboat_ids=tug_ids,
                    task_id=task_id,
                    positions=positions,
                    start_time=actual_start_time
                ), algorithm_data

    # fallback if no feasible insertion found for any unassigned task
    return None, algorithm_data
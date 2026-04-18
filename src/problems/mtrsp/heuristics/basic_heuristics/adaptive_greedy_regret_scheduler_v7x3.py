from src.problems.mtrsp.components import *
import numpy as np

def adaptive_greedy_regret_scheduler_v7x3(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance characteristics analysis:
    - Low differentiation suggests a high-density scenario where local greedy choices 
      often lead to similar results.
    - Strategy: Use a 'Regret-Proximity' hybrid. Instead of just picking the closest task,
      it evaluates the 'Total Slack' (Time Window Upper - Earliest Arrival) and balances
      it with the 'Horsepower Efficiency' (minimizing wasted HP).
    - It specifically targets unassigned tasks that are nearing their time window deadline.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    
    # Extract helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned = get_unassigned_tasks()
    if not unassigned:
        return None, algorithm_data

    # Scoring mechanism for Task-Tugboat pairs
    # Focus on tasks with narrow windows or early deadlines
    best_candidate = None
    best_score = float('inf')

    # Sort tugboats by current time to keep the schedule compact
    tugboat_indices = list(range(num_tugboats))
    tugboat_states = {k: get_tugboat_state(k) for k in tugboat_indices}
    
    for tid in unassigned:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find feasible tugboats for this task
        feasible_tugs = []
        for k in tugboat_indices:
            arrival_time = compute_arrival_time(k, tid)
            # Earliest start is max of arrival and window lower
            start_time = max(arrival_time, tw_lower[t_idx])
            
            if start_time <= tw_upper[t_idx]:
                # Check fuel (simplified check)
                current_fuel = get_tugboat_fuel_used(k)
                if current_fuel < problem_state['tugboat_fuel_capacity'][k] * 0.95:
                    feasible_tugs.append((k, start_time))
        
        if not feasible_tugs:
            continue
            
        # Strategy for Instance 31: Greedy Selection with HP Matching
        # Sort potential tugboats by HP to minimize waste
        feasible_tugs.sort(key=lambda x: tug_hp[x[0]])
        
        # Try to satisfy HP requirement with minimum number of tugs
        assigned_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for k, start in feasible_tugs:
            assigned_tugs.append(k)
            current_hp += tug_hp[k]
            latest_start = max(latest_start, start)
            
            if current_hp >= req_hp:
                break
            if len(assigned_tugs) >= max_tugs:
                break
        
        if current_hp >= req_hp:
            # MODULE MUTATION: Refined Scoring Logic
            # Incorporate "Task Urgency" (tw_upper) and "Tightness" (slack) 
            # to prevent blocking future tasks in high-density scenarios.
            slack = tw_upper[t_idx] - latest_start
            hp_waste = current_hp - req_hp
            urgency = tw_upper[t_idx]
            
            # Use a weighted combination that prioritizes tasks that MUST be done soon
            # and those that have very little flexibility (slack).
            score = (latest_start * 1.0) + (urgency * 0.8) + (slack * 0.4) + (hp_waste * 0.05)
            
            if score < best_score:
                best_score = score
                best_candidate = (assigned_tugs, tid, latest_start)

    if best_candidate:
        tugs, task, start = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=task, start_time=start), algorithm_data

    return None, algorithm_data
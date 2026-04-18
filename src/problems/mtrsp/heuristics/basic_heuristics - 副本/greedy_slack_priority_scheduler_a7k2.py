from src.problems.mtrsp.components import *
import numpy as np

def greedy_slack_priority_scheduler_a7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 Analysis:
    - High task density with overlapping time windows.
    - Low differentiation suggests that standard greedy or bottleneck approaches 
      fail to capture the subtle 'slack' available in the planning horizon.
    - This heuristic prioritizes tasks based on a 'Tightness-Horsepower' index 
      and assigns them to the tugboat that minimizes the incremental arrival time 
      while preserving the most fuel for later high-demand tasks.
    """
    
    # 1. Extract basic state
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    
    # 2. Rank unassigned tasks by urgency and requirement
    # Urgency = 1 / (upper_window - lower_window + small_epsilon)
    # Priority = Urgency * min_horsepower
    task_priorities = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        urgency = 1.0 / (window_width + 0.1)
        priority = urgency * task_min_hp[idx]
        task_priorities.append((priority, t_id))
    
    # Sort tasks: highest priority first
    task_priorities.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Try to schedule the highest priority task
    for _, task_id in task_priorities:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        limit_tugs = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            
            # Earliest start is max(arrival, window_lower)
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Feasibility Check: Time window
            if start_time > task_tw_upper[t_idx]:
                continue
                
            # Feasibility Check: Fuel (Heuristic check)
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            fuel_cap = problem_state['tugboat_fuel_capacity'][k]
            if fuel_used > fuel_cap * 0.95: # Buffer for return trip
                continue
                
            candidate_tugs.append({
                'id': k,
                'start_time': start_time,
                'hp': tug_hp[k],
                'efficiency': problem_state['tugboat_alpha'][k] # Fuel rate
            })
            
        if not candidate_tugs:
            continue
            
        # For the selected task, we need to pick a subset of tugboats
        # that satisfy horsepower and max_tugs constraints.
        # Strategy: Pick tugboats that start earliest to minimize idle time.
        candidate_tugs.sort(key=lambda x: (x['start_time'], x['efficiency']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_start = max(latest_start, tug['start_time'])
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= limit_tugs:
                break
        
        # Final validation of the group
        if current_hp >= req_hp and len(selected_tugs) <= limit_tugs:
            # Check if latest_start still fits in window
            if latest_start <= task_tw_upper[t_idx]:
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                ), algorithm_data

    # 4. If no task can be appended, return None
    return None, algorithm_data
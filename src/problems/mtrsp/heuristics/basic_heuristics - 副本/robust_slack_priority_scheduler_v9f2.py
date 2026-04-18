from src.problems.mtrsp.components import *
import numpy as np

def robust_slack_priority_scheduler_v9f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    A robust Greedy Slack-Priority Scheduler.
    Fixes feasibility by:
    1. Synchronizing start times across all collaborative tugboats.
    2. Explicitly checking return-to-depot feasibility (time and fuel).
    3. Re-validating all constraints after the final 'latest_start' is determined.
    """
    
    # 1. Extract helper functions and state
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Identify candidate tasks based on Slack-Horsepower Ratio
    # current_time_ref is the earliest any tugboat becomes available
    tugboat_times = [get_tugboat_state(k)['current_time'] for k in range(num_tugboats)]
    current_time_ref = min(tugboat_times) if tugboat_times else 0
    
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        # Priority to tasks with tight windows relative to current time
        slack = task_tw_upper[idx] - current_time_ref
        hp_req = task_min_hp[idx]
        # Avoid division by zero, prioritize higher HP and lower slack
        score = hp_req / (max(0.01, slack))
        task_scores.append((tid, score))
    
    # Sort tasks by priority score descending
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 3. Try to schedule the best task
    for tid, _ in task_scores:
        idx = tid - 1
        min_hp_needed = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Gather potential tugboats for this task
        potential_tugs = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, tid)
            # Tugboat k can start at the earliest of its arrival or the task's window
            earliest_k_start = max(arrival_time, task_tw_lower[idx])
            
            # Basic feasibility check for this tugboat
            if earliest_k_start <= task_tw_upper[idx]:
                potential_tugs.append({
                    'id': k,
                    'hp': tugboat_hp[k],
                    'earliest_start': earliest_k_start,
                    'fuel_rate_travel': problem_state['tugboat_beta'][k],
                    'fuel_rate_service': problem_state['tugboat_alpha'][k]
                })
        
        # Sort by HP descending to minimize number of boats used
        potential_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        # 4. Try to form a valid team
        selected_tugs = []
        current_hp = 0.0
        required_start_time = 0.0
        
        for tug in potential_tugs:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            required_start_time = max(required_start_time, tug['earliest_start'])
            
            if current_hp >= min_hp_needed:
                break
        
        # 5. Rigorous Multi-Boat Feasibility Check
        if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Check if the synchronized start time is still within the task's upper bound
            if required_start_time <= task_tw_upper[idx]:
                
                is_feasible = True
                for tug in selected_tugs:
                    k = tug['id']
                    # Calculate fuel for this new task
                    # 1. Travel to task (already in current fuel via compute_arrival_time logic)
                    dist_to_task = max(0, required_start_time - get_tugboat_state(k)['current_time'])
                    # 2. Service fuel
                    service_fuel = tug['fuel_rate_service'] * tug['hp'] * task_service_time[idx]
                    # 3. Return to depot fuel
                    end_node = num_tasks + 1
                    return_key = f"{tid}_{end_node}"
                    return_travel_time = time_matrix.get(return_key, 0)
                    return_fuel = tug['fuel_rate_travel'] * tug['hp'] * return_travel_time
                    
                    total_estimated_fuel = get_tugboat_fuel_used(k) + service_fuel + return_fuel
                    
                    # Check Time: finish task + return to depot
                    finish_time = required_start_time + task_service_time[idx]
                    total_time = finish_time + return_travel_time
                    
                    if total_estimated_fuel > tugboat_fuel_cap[k] or total_time > planning_horizon:
                        is_feasible = False
                        break
                
                if is_feasible:
                    return AppendTaskOperator(
                        tugboat_ids=[t['id'] for t in selected_tugs],
                        task_id=tid,
                        start_time=required_start_time
                    ), algorithm_data

    return None, algorithm_data
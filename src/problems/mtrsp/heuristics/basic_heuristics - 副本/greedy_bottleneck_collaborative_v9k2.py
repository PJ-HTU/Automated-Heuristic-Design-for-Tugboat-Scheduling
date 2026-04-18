from src.problems.mtrsp.components import *
import numpy as np

def greedy_bottleneck_collaborative_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 characteristics:
    - Low differentiation suggests a high density of tasks or tight time windows where 
      standard greedy approaches fail to prioritize 'bottleneck' tasks.
    - This heuristic focuses on 'Most Constrained Task First' using a dynamic 
      scoring mechanism that combines time window urgency, horsepower requirement 
      intensity, and the number of available tugboats that can reach the task in time.
    - It specifically targets collaborative assignments for tasks with high 
      minimum horsepower requirements (H_s^min).
    """
    
    # 1. Get current state info
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_solution)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract input data for scoring
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    num_tugs = problem_state['num_tugboats']
    
    best_op = None
    best_score = -float('inf')

    # 3. Evaluate unassigned tasks based on a bottleneck-first logic
    for task_id in unassigned_tasks:
        idx = task_id - 1
        
        # Calculate Task Pressure Score
        tw_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        
        # Find feasible tugboats and their earliest arrival
        feasible_tugs = []
        for k in range(num_tugs):
            state = problem_state['get_tugboat_state'](k, current_solution)
            arrival_time = problem_state['compute_arrival_time'](k, task_id, current_solution)
            
            # Check time feasibility
            earliest_start = max(arrival_time, task_tw_lower[idx])
            if earliest_start <= task_tw_upper[idx]:
                # Check fuel feasibility (approximate)
                fuel_used = problem_state['get_tugboat_fuel_used'](k, current_solution)
                if fuel_used < problem_state['tugboat_fuel_capacity'][k] * 0.9: # Buffer
                    feasible_tugs.append((k, earliest_start, tug_hp[k]))
        
        if not feasible_tugs:
            continue
            
        # Sort feasible tugboats by earliest start time
        feasible_tugs.sort(key=lambda x: x[1])
        
        # Try to satisfy horsepower requirement with minimum number of tugboats
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for k_id, arr, hp in feasible_tugs:
            if len(selected_tugs) < task_max_tugs[idx]:
                selected_tugs.append(k_id)
                current_hp += hp
                max_arrival = max(max_arrival, arr)
                if current_hp >= hp_req:
                    break
        
        # Check if requirements met
        if current_hp >= hp_req:
            # Score: High HP requirement + Tight Time Window - Late Start Time
            # We want to pick tasks that are hard to satisfy but can be done early
            urgency = 1.0 / tw_width
            hp_intensity = hp_req / np.mean(tug_hp)
            
            # Special logic for Instance 31: prioritize tasks that utilize multiple tugboats 
            # effectively without pushing the schedule too late.
            score = (hp_intensity * 50.0) + (urgency * 20.0) - (max_arrival * 5.0)
            
            if score > best_score:
                best_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_arrival
                )

    # 4. Return the best operator found
    return best_op, algorithm_data
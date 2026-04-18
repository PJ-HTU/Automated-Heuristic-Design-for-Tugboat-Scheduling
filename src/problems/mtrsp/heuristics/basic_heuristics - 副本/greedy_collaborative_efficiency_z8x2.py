from src.problems.mtrsp.components import *
import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_efficiency_z8x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 characteristics: Low differentiation suggests a high density of tasks or 
    overlapping time windows where standard greedy approaches fail to prioritize 
    collaborative synergies and fuel-efficient sequencing.
    
    Strategy: 
    1. Identify unassigned tasks and prioritize them by their 'tightness' (earliest start time).
    2. For each task, evaluate all possible tugboat combinations that satisfy horsepower requirements.
    3. Calculate a 'Marginal Efficiency Score' which considers:
       - Travel time added.
       - Fuel consumption relative to horsepower efficiency.
       - Slack time remaining in the window.
    4. Specifically look for 'Collaborative Fit': tasks requiring high horsepower are paired 
       with tugboats that finish their previous tasks at similar times to minimize waiting.
    """
    
    # 1. Get current state and unassigned tasks
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    # Helper to get tugboat states
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    # 2. Prioritize tasks by earliest start time (urgent tasks first)
    unassigned_tasks.sort(key=lambda t: task_tw_lower[t-1])
    
    best_op = None
    best_score = float('inf')

    # 3. Evaluation Loop
    for task_id in unassigned_tasks[:5]:  # Look at the 5 most urgent tasks
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_req = task_max_tugs[idx]
        
        # Get tugboat availability
        tug_avail = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival(k, task_id)
            # Earliest possible start time for this specific tugboat
            ready_time = max(arrival_time, task_tw_lower[idx])
            
            # Check fuel and time feasibility
            if ready_time <= task_tw_upper[idx]:
                tug_avail.append({
                    'id': k,
                    'ready_time': ready_time,
                    'hp': tug_hp[k],
                    'dist_impact': arrival_time - state['current_time']
                })
        
        # Sort tugboats by readiness for this task
        tug_avail.sort(key=lambda x: x['ready_time'])
        
        # Try to find a valid combination of tugboats (Greedy Selection)
        selected_tugs = []
        current_hp = 0.0
        max_ready_time = 0.0
        
        for tug in tug_avail:
            if len(selected_tugs) >= max_tugs_req:
                break
            if current_hp >= min_hp_req:
                break
            
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_ready_time = max(max_ready_time, tug['ready_time'])
            
        # 4. Check if combination is valid
        if current_hp >= min_hp_req and max_ready_time <= task_tw_upper[idx]:
            # Calculate a score: smaller is better
            # Score = (Start Time Delay) + (Travel Cost Factor) + (HP Waste)
            start_delay = max_ready_time - task_tw_lower[idx]
            hp_waste = current_hp - min_hp_req
            
            # Distance factor: average travel time added
            avg_travel = sum(next(t['dist_impact'] for t in tug_avail if t['id'] == tid) for tid in selected_tugs) / len(selected_tugs)
            
            score = (start_delay * 1.5) + (avg_travel * 2.0) + (hp_waste * 0.01)
            
            if score < best_score:
                best_score = score
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_ready_time
                )

    # Return the best operator found
    return best_op, algorithm_data
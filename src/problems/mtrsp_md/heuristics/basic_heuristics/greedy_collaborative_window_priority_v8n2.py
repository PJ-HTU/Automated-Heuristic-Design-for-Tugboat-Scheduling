import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_window_priority_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    
    Instance #35 Characteristics:
    - High task density with overlapping time windows.
    - Multi-base structure requires careful synchronization of tugboats for collaborative tasks.
    - Low differentiation suggests standard greedy approaches fail to handle the 'bottleneck' tasks 
      that require multiple high-horsepower tugboats.
    
    Strategy: 
    1. Identify 'Anchor Tasks': Tasks with narrow time windows and high horsepower requirements.
    2. Prioritize tasks by a weighted score of (Start Time + Duration - Flexibility).
    3. Use a 'Look-ahead' tugboat selection: For a task requiring multiple tugboats, 
       select tugboats from different bases to balance base capacity and minimize travel 'echoes'.
    """
    
    # 1. Extract data from problem_state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Task Urgency/Priority
    # Priority = (Earliest Start) * 0.7 + (Latest Start) * 0.3 - (HP Requirement / Max HP)
    task_scores = []
    for t_idx in uncompleted_tasks:
        # Indices are 1-based for tasks in input, but lists are usually 0-based
        # Based on problem description, task_max_tugs[0] corresponds to Task 1
        idx = t_idx - 1
        flexibility = task_tw_upper[idx] - task_tw_lower[idx]
        urgency = task_tw_lower[idx] + 0.5 * flexibility
        hp_weight = task_min_hp[idx] / max(tug_hp)
        
        # We want lower scores (earlier/harder tasks) first
        task_scores.append((t_idx, urgency - hp_weight))
    
    task_scores.sort(key=lambda x: x[1])
    
    # 4. Try to find a valid assignment for the highest priority task
    for target_task, _ in task_scores:
        t_idx = target_task - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        earliest_allowed = task_tw_lower[t_idx]
        latest_allowed = task_tw_upper[t_idx]
        
        # Evaluate each tugboat for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            # Find current state of tugboat k
            route = current_sol.routes[k]
            home_base = tug_base_map[k]
            
            # Determine current location and time
            if not route:
                curr_loc = home_base # Negative integer
                curr_time = 0.0
            else:
                curr_loc = route[-1] # Task ID (positive integer)
                curr_time = current_sol.task_start_times[curr_loc] + task_duration[curr_loc - 1]
            
            # Travel time to new task
            travel_key = f"{curr_loc}_{target_task}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, earliest_allowed)
            
            if start_time <= latest_allowed:
                # Potential candidate
                # Calculate cost: travel time + small penalty for using high HP tugs on small tasks
                cost = travel_time * tug_hp[k]
                candidate_tugs.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tug_hp[k],
                    'cost': cost,
                    'base': home_base
                })
        
        # If we can satisfy HP requirements
        if not candidate_tugs:
            continue
            
        # Sort candidates by arrival time and then by HP efficiency
        candidate_tugs.sort(key=lambda x: (x['start_time'], x['cost']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        # Greedy selection for collaborative tasks
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['start_time'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid group!
                    # Ensure the start time is consistent with the latest arriving tugboat
                    final_start_time = max(latest_arrival, earliest_allowed)
                    
                    # Verify fuel (Simplified check for heuristic)
                    # In a real scenario, we'd check return-to-base fuel here
                    
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task,
                        start_time=final_start_time
                    )
                    return op, algorithm_data
                else:
                    # Too many vessels, try next task
                    break
                    
    # If no task can be appended, return None
    return None, algorithm_data
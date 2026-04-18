from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_bottleneck_h4x9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #44.
    
    Analysis of Instance #44 characteristics:
    - High task density with tight time windows.
    - Many tasks require collaborative service (multiple tugboats).
    - High penalty for uncompleted tasks (W=10000).
    
    Strategy: 
    1. Identify 'bottleneck' tasks: Tasks with the earliest 'latest start' (b_s) and high horsepower requirements.
    2. Use a 'Virtual Team' approach: Instead of assigning tugboats one by one, identify 
       a group of tugboats that can satisfy the HP requirement with minimum collective fuel waste.
    3. Temporal Synchronization: Prioritize tasks that allow tugboats to stay 'in sync' (similar completion times).
    """
    
    # 1. Extract state information
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    
    # 2. Sort unassigned tasks by a priority score
    # Priority = Earliest Deadline (b_s) + weight * HP_Requirement
    # This targets the most restrictive tasks first.
    task_priorities = []
    for tid in unassigned_tasks:
        idx = tid - 1
        # Normalize deadline and HP to create a balanced score
        deadline_score = task_tw_upper[idx] / problem_state['planning_horizon']
        hp_score = task_min_hp[idx] / max(task_min_hp) if max(task_min_hp) > 0 else 0
        priority = deadline_score * 0.7 + hp_score * 0.3
        task_priorities.append((tid, priority))
    
    # Sort tasks by priority (lowest score = highest priority)
    task_priorities.sort(key=lambda x: x[1])
    
    # 3. Try to find a feasible assignment for the highest priority tasks
    for target_task_id, _ in task_priorities:
        t_idx = target_task_id - 1
        
        # Get tugboat states
        tug_states = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, target_task_id)
            
            # Earliest possible start for this tugboat is max(arrival, task_tw_lower)
            possible_start = max(arrival_time, task_tw_lower[t_idx])
            
            # Check individual feasibility
            if possible_start <= task_tw_upper[t_idx]:
                # Calculate fuel cost for this specific tugboat joining the task
                # Transit + Service
                dist_key = f"{state['current_location']}_{target_task_id}"
                transit_time = problem_state['time_matrix'].get(dist_key, 1000.0)
                fuel_cost = (problem_state['tugboat_beta'][k] * tugboat_hp[k] * transit_time) + \
                            (problem_state['tugboat_alpha'][k] * tugboat_hp[k] * task_service_time[t_idx])
                
                # Check fuel capacity
                if problem_state['get_tugboat_fuel_used'](k) + fuel_cost <= problem_state['tugboat_fuel_capacity'][k]:
                    tug_states.append({
                        'id': k,
                        'start': possible_start,
                        'hp': tugboat_hp[k],
                        'fuel_inc': fuel_cost
                    })

        if not tug_states:
            continue

        # 4. Greedy Team Selection: Select tugboats to satisfy HP requirement
        # Sort candidates by (start_time, fuel_increment)
        tug_states.sort(key=lambda x: (x['start'], x['fuel_inc']))
        
        selected_tugs = []
        current_hp = 0.0
        max_start_time = 0.0
        
        for ts in tug_states:
            selected_tugs.append(ts['id'])
            current_hp += ts['hp']
            max_start_time = max(max_start_time, ts['start'])
            
            # Check if requirements met
            if current_hp >= task_min_hp[t_idx] and len(selected_tugs) <= task_max_tugs[t_idx]:
                # Double check that the latest arrival still fits the window
                if max_start_time <= task_tw_upper[t_idx]:
                    # Success! Found a team.
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task_id,
                        start_time=max_start_time
                    ), algorithm_data
            
            # If we exceeded max tugs, stop this task search
            if len(selected_tugs) >= task_max_tugs[t_idx]:
                break

    # If no task can be appended greedily, return None
    return None, algorithm_data
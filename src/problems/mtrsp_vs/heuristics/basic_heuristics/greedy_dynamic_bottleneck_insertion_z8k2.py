import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_dynamic_bottleneck_insertion_z8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Analysis of Instance #26:
    This instance shows low differentiation, suggesting that standard greedy or regret-based 
    approaches get stuck in similar local optima. This heuristic employs a 'Dynamic 
    Bottleneck First' strategy, prioritizing tasks that have high HP requirements 
    relative to available tugboats and tight time windows, while optimizing 
    transit speeds to 'squeeze' tasks into schedules.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # Identify unsolved tasks
    unsolved = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved:
        # If all solved, return a dummy or just the existing solution state
        return None, algorithm_data

    # 2. Heuristic Logic: Dynamic Bottleneck Scoring
    # Score tasks based on HP demand and TW tightness
    task_scores = []
    for tid in unsolved:
        idx = tid - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_demand = task_min_hp[idx]
        # Bottleneck score: High HP and Tight TW = High Score
        score = hp_demand / (tw_width + 0.1)
        task_scores.append((score, tid))
    
    # Sort tasks by score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Try to insert the highest bottleneck task
    for _, target_task in task_scores:
        idx = target_task - 1
        
        # Find best tugboat combination for this task
        # Sort tugboats by HP descending to satisfy min_hp efficiently
        available_tugs = sorted(range(num_tugs), key=lambda k: tug_hp[k], reverse=True)
        
        # Simple search for a valid set of tugboats
        selected_tugs = []
        current_hp = 0.0
        for k in available_tugs:
            if len(selected_tugs) < task_max_tugs[idx]:
                selected_tugs.append(k)
                current_hp += tug_hp[k]
                if current_hp >= task_min_hp[idx]:
                    break
        
        if current_hp < task_min_hp[idx]:
            continue # Cannot satisfy HP requirement
            
        # 4. Determine feasible insertion position and speeds
        # We try to append to the end of selected tugboat routes
        max_ready_time = 0.0
        transit_speeds_to = []
        
        possible_to_schedule = True
        for k in selected_tugs:
            route = current_sol.routes[k]
            last_node = route[-1] if route else 0
            
            # Calculate earliest arrival at target_task using fast transit (speed index 2)
            dist_key = f"{last_node}_{target_task}"
            if last_node == 0:
                dist_key = f"0_{target_task}"
            
            dist = dist_matrix.get(dist_key, 1000.0)
            
            # Earliest time tug is free
            if not route:
                free_time = 0.0
            else:
                last_task = route[-1]
                last_start = current_sol.task_start_times[last_task]
                last_speed_idx = current_sol.task_service_speeds[last_task]
                service_time = task_service_dist[last_task-1] / speed_values[last_speed_idx]
                free_time = last_start + service_time
            
            # Try medium speed first, then fast if needed
            arrival_time = free_time + (dist / speed_values[1])
            speed_idx = 1
            if arrival_time > task_tw_upper[idx]:
                arrival_time = free_time + (dist / speed_values[2])
                speed_idx = 2
            
            if arrival_time > task_tw_upper[idx]:
                possible_to_schedule = False
                break
            
            max_ready_time = max(max_ready_time, arrival_time, task_tw_lower[idx])
            transit_speeds_to.append(speed_idx)
            
        if possible_to_schedule and max_ready_time <= task_tw_upper[idx]:
            # Final check: can the task be finished within planning horizon?
            # Use medium service speed (1)
            service_speed = 1
            service_time = task_service_dist[idx] / speed_values[service_speed]
            if max_ready_time + service_time <= problem_state['planning_horizon']:
                
                # Create the operator
                from mtrsp_vs_framework import AppendTaskOperator
                
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task,
                    start_time=max_ready_time,
                    service_speed=service_speed,
                    transit_speeds_to=transit_speeds_to,
                    transit_speeds_from=[1] * len(selected_tugs) # Medium speed back to depot
                )
                return op, algorithm_data

    # If no bottleneck task can be inserted, return None
    return None, algorithm_data
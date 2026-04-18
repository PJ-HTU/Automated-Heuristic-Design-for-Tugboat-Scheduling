from src.problems.mtrsp.components import *
import numpy as np
import random

def greedy_bottleneck_synchronizer_x7p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 suggests a scenario where many tasks have overlapping 
    time windows and varying horsepower requirements. This heuristic focuses on:
    1. Identifying 'bottleneck' tasks: Tasks with narrow time windows or high HP requirements.
    2. Synchronized Assignment: For collaborative tasks, it selects a set of tugboats 
       that minimize the collective 'wait time' and fuel waste.
    3. Look-ahead availability: Prioritizes tugboats that finish their previous 
       task closest to the start of the next feasible window.
    """
    
    # 1. Extract state and unassigned tasks
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Heuristic Task Scoring (Bottleneck First)
    # Score tasks based on urgency (narrow window) and difficulty (HP req)
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        hp_req = problem_state['task_min_horsepower'][idx]
        # Lower score is "more urgent/difficult"
        # We normalize window width by planning horizon and HP by total available
        urgency = window_width / problem_state['planning_horizon']
        difficulty = hp_req / max(1.0, problem_state['total_available_horsepower'])
        score = urgency - (difficulty * 0.5)
        task_scores.append((tid, score))
    
    # Sort tasks: most difficult/urgent first
    task_scores.sort(key=lambda x: x[1])
    
    # 3. Try to schedule the top-ranked tasks
    for tid, _ in task_scores:
        idx = tid - 1
        min_hp = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        a_s = problem_state['task_time_window_lower'][idx]
        b_s = problem_state['task_time_window_upper'][idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(problem_state['num_tugboats']):
            # Check fuel constraints
            current_fuel = problem_state['get_tugboat_fuel_used'](k, current_sol)
            if current_fuel > problem_state['tugboat_fuel_capacity'][k] * 0.95:
                continue
                
            arrival_time = problem_state['compute_arrival_time'](k, tid, current_sol)
            # A tugboat is viable if it can reach before the window closes
            if arrival_time <= b_s:
                wait_time = max(0, a_s - arrival_time)
                # Cost function for this tugboat: wait time + travel distance (implied by arrival time)
                tug_score = max(arrival_time, a_s) 
                tugboat_candidates.append({
                    'id': k,
                    'ready_time': arrival_time,
                    'score': tug_score,
                    'hp': problem_state['tugboat_horsepower'][k]
                })
        
        # Sort tugboats by readiness
        tugboat_candidates.sort(key=lambda x: x['score'])
        
        # 4. Greedy Selection of Tugboat Group
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['ready_time'])
            
            # Check if requirements met
            if accumulated_hp >= min_hp:
                # Determine start time (must be within window)
                start_time = max(latest_arrival, a_s)
                
                if start_time <= b_s and len(selected_tugs) <= max_tugs:
                    # Found a valid assignment group
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=tid,
                        start_time=start_time
                    ), algorithm_data
                else:
                    # If we exceeded tugboat count or time, this task can't be 
                    # started by this specific combination of earliest tugs
                    break 
            
            if len(selected_tugs) >= max_tugs:
                break

    # 5. Fallback: If no complex assignment works, return None to let other heuristics try
    return None, algorithm_data
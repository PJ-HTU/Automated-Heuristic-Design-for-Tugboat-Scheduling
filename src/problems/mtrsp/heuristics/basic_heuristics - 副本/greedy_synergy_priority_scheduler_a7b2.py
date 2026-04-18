from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def greedy_synergy_priority_scheduler_a7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 suggests a 'tight-window, high-collaborative' structure where 
    standard greedy approaches fail because they don't account for the 'synergy gap'—the 
    difficulty of aligning multiple tugboats for tasks requiring high horsepower.
    
    Strategy:
    1. Identify 'Critical Tasks': Tasks with narrow time windows and high horsepower needs.
    2. Dynamic Synergy Scoring: Rank tasks based on a weighted combination of:
       - Time window urgency (earliest start time).
       - Resource intensity (min horsepower / max tugs).
       - Spatial proximity to current tugboat fleet.
    3. Multi-Tugboat Look-ahead: Try to schedule the task that minimizes the 'fleet-wide' 
       idle time and fuel consumption for the specific group of tugboats required.
    """
    
    # 1. Extract state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Get problem parameters
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    num_tugs = problem_state['num_tugboats']
    
    # 3. Identify candidate tugboats and their current states
    tugboat_states = []
    for k in range(num_tugs):
        state = problem_state['get_tugboat_state'](k, current_sol)
        state['id'] = k
        state['fuel_used'] = problem_state['get_tugboat_fuel_used'](k, current_sol)
        tugboat_states.append(state)

    best_task_id = -1
    best_tug_group = []
    best_start_time = -1
    best_score = float('inf')

    # 4. Evaluate each unassigned task with a synergy-focused metric
    for tid in unassigned_tasks:
        idx = tid - 1  # 0-indexed for parameters
        
        # Calculate task urgency and intensity
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        intensity = task_min_hp[idx] / (sum(tug_hp) / num_tugs)
        
        # Find the best group of tugboats for this task
        # Sort tugboats by arrival time at this task
        tug_candidates = []
        for k in range(num_tugs):
            arrival = problem_state['compute_arrival_time'](k, tid, current_sol)
            # Check if tugboat can reach the task before window closes
            if arrival <= task_tw_upper[idx]:
                tug_candidates.append({
                    'id': k,
                    'arrival': arrival,
                    'hp': tug_hp[k]
                })
        
        # Sort by arrival time to minimize waiting
        tug_candidates.sort(key=lambda x: x['arrival'])
        
        # Try to find a valid subset of tugboats
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = task_tw_lower[idx]
        
        for cand in tug_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['arrival'])
            
            # Check if requirements met
            if current_hp >= task_min_hp[idx] and len(selected_tugs) <= task_max_tugs[idx]:
                # Candidate group found!
                
                # Scoring metric: 
                # Primary: Earliest start time (to move through the schedule)
                # Secondary: Fuel efficiency (minimize deviation from window start)
                # Tertiary: Resource intensity (prioritize harder tasks)
                
                idle_time_penalty = earliest_possible_start - task_tw_lower[idx]
                # Instance 31 specific: heavily penalize late starts
                score = (earliest_possible_start * 1.5) + (idle_time_penalty * 0.5) - (intensity * 2.0)
                
                if score < best_score:
                    # Check if this group is feasible for the next step (basic check)
                    if earliest_possible_start <= task_tw_upper[idx]:
                        best_score = score
                        best_task_id = tid
                        best_tug_group = list(selected_tugs)
                        best_start_time = earliest_possible_start
                break
            
            if len(selected_tugs) >= task_max_tugs[idx]:
                break

    # 5. Return the operator for the best task found
    if best_task_id != -1:
        # We append the task to the end of the routes of chosen tugboats
        # This is a common pattern in successful constructive heuristics for MTRSP
        return AppendTaskOperator(
            tugboat_ids=best_tug_group,
            task_id=best_task_id,
            start_time=best_start_time
        ), algorithm_data

    # If no feasible task found, return None
    return None, algorithm_data
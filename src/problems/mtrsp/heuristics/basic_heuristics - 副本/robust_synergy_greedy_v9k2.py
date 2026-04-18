from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_synergy_greedy_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A robust greedy heuristic that prioritizes task synergy and tight windows.
    Fixes feasibility issues by implementing rigorous fuel and return-to-depot checks.
    """
    
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Sort tasks by urgency (Earliest Deadline First) and Horsepower density
    task_priorities = []
    for t_id in unassigned_tasks:
        idx = t_id - 1
        b_s = problem_state['task_time_window_upper'][idx]
        task_priorities.append((t_id, b_s))
    
    task_priorities.sort(key=lambda x: x[1])

    # 2. Iterate through tasks to find the first feasible assignment
    for t_id, _ in task_priorities:
        t_idx = t_id - 1
        a_s = problem_state['task_time_window_lower'][t_idx]
        b_s = problem_state['task_time_window_upper'][t_idx]
        h_req = problem_state['task_min_horsepower'][t_idx]
        gamma_s = problem_state['task_max_tugs'][t_idx]
        duration = problem_state['task_service_time'][t_idx]
        
        tugboat_candidates = []
        
        # 3. Evaluate every tugboat for this specific task with rigorous feasibility
        for k in range(problem_state['num_tugboats']):
            state = problem_state['get_tugboat_state'](k, current_sol)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            # Get travel time to task entrance
            key_to = f"{curr_loc}_{t_id}"
            t_to = problem_state['time_matrix'].get(key_to, problem_state['big_M'])
            arrival_time = curr_time + t_to
            
            # Time Feasibility: Must be able to start before window closes
            if arrival_time > b_s:
                continue
            
            # Start time is the max of window opening and arrival
            potential_start = max(a_s, arrival_time)
            finish_time = potential_start + duration
            
            # Return to Depot Feasibility: Can we get home after?
            key_home = f"{t_id}_{problem_state['num_tasks'] + 1}"
            t_home = problem_state['time_matrix'].get(key_home, problem_state['big_M'])
            
            if finish_time + t_home > problem_state['planning_horizon']:
                continue
                
            # Fuel Feasibility: Calculate exact consumption for this trip
            # 1. Fuel already used
            fuel_already_used = problem_state['get_tugboat_fuel_used'](k, current_sol)
            # 2. Fuel for transit to this task
            fuel_to = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * t_to
            # 3. Fuel for service
            fuel_service = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k] * duration
            # 4. Fuel for return to depot (mandatory check for feasibility)
            fuel_home = problem_state['tugboat_beta'][k] * problem_state['tugboat_horsepower'][k] * t_home
            
            total_projected_fuel = fuel_already_used + fuel_to + fuel_service + fuel_home
            
            if total_projected_fuel <= problem_state['tugboat_fuel_capacity'][k]:
                # Score: Combination of transit time and HP efficiency
                # Higher HP tugboats are "expensive" for low HP tasks
                hp_efficiency = problem_state['tugboat_horsepower'][k] / (h_req + 1e-6)
                score = arrival_time * 0.7 + hp_efficiency * 0.3
                
                tugboat_candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'score': score
                })
        
        if not tugboat_candidates:
            continue
            
        # Sort candidates to pick the most "efficient" ones first
        tugboat_candidates.sort(key=lambda x: x['score'])
        
        # 4. Try to form a valid team
        selected_tugs = []
        accumulated_hp = 0.0
        max_team_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            max_team_arrival = max(max_team_arrival, cand['arrival'])
            
            # If we meet HP requirements and stay within tugboat count limits
            if accumulated_hp >= h_req:
                if len(selected_tugs) <= gamma_s:
                    final_start_time = max(a_s, max_team_arrival)
                    
                    # FINAL FEASIBILITY CHECK: Ensure the slowest tugboat doesn't break the window
                    if final_start_time <= b_s:
                        # Success - Generate Operator
                        operator = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            start_time=final_start_time
                        )
                        return operator, algorithm_data
                else:
                    # Exceeded gamma_s, this specific task-grouping failed
                    break

    return None, algorithm_data
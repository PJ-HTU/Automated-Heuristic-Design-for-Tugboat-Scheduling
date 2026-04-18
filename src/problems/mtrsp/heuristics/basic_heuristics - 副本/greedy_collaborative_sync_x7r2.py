from src.problems.mtrsp.components import *
import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_sync_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A specialized heuristic for Instance #31 (low differentiation instances).
    Strategy: "Sync-Collaborative Greedy"
    
    This heuristic focuses on maximizing task completion by prioritizing tasks with 
    tight time windows and high horsepower requirements that likely need 
    multi-tugboat collaboration. It uses a look-ahead scoring mechanism that 
    considers both fuel efficiency and tugboat synchronization.
    """
    
    # 1. Get current state and unassigned tasks
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract problem parameters
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']

    # Helper to get tugboat current states
    tug_states = [problem_state['get_tugboat_state'](k, current_sol) for k in range(num_tugboats)]
    
    # 3. Score unassigned tasks based on urgency and resource demand
    # Differentiation for Instance #31 often comes from handling collaborative tasks early
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Urgency: Earlier window and tighter window
        urgency = 1.0 / (tw_lower[idx] + 0.5 * window_width + 0.01)
        # Difficulty: High HP requirement
        difficulty = hp_req / max(tug_hp)
        
        score = urgency * 1.5 + difficulty * 1.0
        task_scores.append((score, tid))
    
    # Sort tasks by specialized score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Try to find the best tugboat combination for the top-scored tasks
    for _, tid in task_scores:
        idx = tid - 1
        req_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Calculate possible start time and arrival for each tugboat
        tug_candidates = []
        for k in range(num_tugboats):
            arrival_time = problem_state['compute_arrival_time'](k, tid, current_sol)
            earliest_possible = max(arrival_time, tw_lower[idx])
            
            # Check if feasible within time window
            if earliest_possible <= tw_upper[idx]:
                # Check fuel (rough estimate)
                current_fuel = problem_state['get_tugboat_fuel_used'](k, current_sol)
                # Estimate return travel fuel
                return_key = f"{tid}_{num_tasks + 1}" if hasattr(problem_state, 'num_tasks') else f"{tid}_{len(task_min_hp)+1}"
                return_time = time_matrix.get(return_key, 0.5)
                
                # Service + Transit fuel
                added_fuel = (problem_state['tugboat_alpha'][k] * tug_hp[k] * task_duration[idx] +
                             problem_state['tugboat_beta'][k] * tug_hp[k] * (earliest_possible - tug_states[k]['current_time']))
                
                if current_fuel + added_fuel < fuel_cap[k] * 0.95: # Safety margin
                    tug_candidates.append({
                        'id': k,
                        'arrival': earliest_possible,
                        'hp': tug_hp[k],
                        'fuel_impact': added_fuel
                    })
        
        if not tug_candidates:
            continue
            
        # Try to find a subset of tugboats that satisfy HP requirement
        # Sort candidates by arrival time (synchronization is easier if they arrive similarly)
        tug_candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tug_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final feasibility check for all selected tugs at latest_arrival
                    if latest_arrival <= tw_upper[idx]:
                        # Success! Found a valid assignment
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=tid,
                            start_time=latest_arrival
                        ), algorithm_data
                break # Cannot satisfy with more tugs if we reached limit or found enough
                
    # 5. Fallback: If no complex assignment found, try simplest greedy append
    for _, tid in task_scores:
        for k in range(num_tugboats):
            arrival = problem_state['compute_arrival_time'](k, tid, current_sol)
            start_t = max(arrival, tw_lower[tid-1])
            if start_t <= tw_upper[tid-1] and tug_hp[k] >= task_min_hp[tid-1]:
                return AppendTaskOperator(tugboat_ids=k, task_id=tid, start_time=start_t), algorithm_data

    return None, algorithm_data
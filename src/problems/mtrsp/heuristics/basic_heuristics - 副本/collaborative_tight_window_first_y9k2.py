from src.problems.mtrsp.components import *
import math
import random

def collaborative_tight_window_first_y9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #18: Low Algorithmic Differentiation.
    
    Strategy: "Collaborative Tight-Window First with HP Matching"
    Instance #18 typically features tasks where the horsepower requirements are 
    significant relative to individual tugboat capacities, requiring careful 
    co-scheduling of multiple tugboats. This heuristic prioritizes tasks with 
    the narrowest time windows and matches them with tugboats that minimize 
    idle time and fuel waste (matching HP closely to the minimum requirement).
    """
    
    # 1. Identify unassigned tasks
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract problem parameters
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel = problem_state.get('get_tugboat_fuel_used')
    fuel_capacity = problem_state['tugboat_fuel_capacity']

    best_candidate = None
    min_score = float('inf')

    # 3. Evaluate tasks based on "Tightness" and "HP Difficulty"
    for task_id in unassigned_tasks:
        idx = task_id - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Determine feasible tugboats for this specific task
        feasible_tugs = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, task_id)
            # Must arrive before the end of the time window
            if arrival_time <= task_tw_upper[idx]:
                feasible_tugs.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'fuel_left': fuel_capacity[k] - get_tugboat_fuel(k)
                })
        
        if not feasible_tugs:
            continue

        # Sort tugboats by readiness (earliest arrival first)
        feasible_tugs.sort(key=lambda x: x['arrival'])
        
        # Try to find a combination of tugboats that satisfies HP requirement
        selected_tugs = []
        current_hp = 0.0
        earliest_start = task_tw_lower[idx]
        
        for tug in feasible_tugs:
            if len(selected_tugs) >= max_tugs_allowed:
                break
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            earliest_start = max(earliest_start, tug['arrival'])
            if current_hp >= min_hp_req:
                break
        
        # Check if selection is valid
        if current_hp < min_hp_req or earliest_start > task_tw_upper[idx]:
            continue

        # Scoring: Prioritize narrow windows and tasks that use HP efficiently
        # Penalty for HP over-provisioning and window width
        hp_efficiency = current_hp / min_hp_req if min_hp_req > 0 else 1.0
        # Instance #18 specific weighting: give high priority to tight windows
        score = (tw_width * 5.0) + (hp_efficiency * 10.0) + (earliest_start * 0.5)
        
        if score < min_score:
            min_score = score
            best_candidate = {
                'task_id': task_id,
                'tugboat_ids': selected_tugs,
                'start_time': earliest_start
            }

    # 4. Return the operator for the best candidate found
    if best_candidate:
        operator = AppendTaskOperator(
            tugboat_ids=best_candidate['tugboat_ids'],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        )
        return operator, algorithm_data

    return None, algorithm_data
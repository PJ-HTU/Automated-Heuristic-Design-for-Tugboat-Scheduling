from src.problems.mtrsp.components import *
import numpy as np

def adaptive_greedy_collaborative_insertion_i31_x8q2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[BaseOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    Instance #31 characteristics: Low differentiation, suggesting a landscape where 
    collaborative tasks are bottlenecked by timing and horsepower distribution.
    
    Strategy: 
    1. Identify unassigned tasks and rank them by 'tightness' (Time Window and Horsepower).
    2. For each task, evaluate a 'Synergy Score' for potential tugboat teams.
    3. The score accounts for:
        - Distance/Travel time from current tugboat locations.
        - Remaining fuel capacity.
        - Horsepower efficiency (avoiding over-committing massive tugs to small tasks).
    4. Pick the best task-team combination and return an Append or Insert operator.
    """
    
    # 1. Extract state information
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper functions
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel_used = problem_state.get('get_tugboat_fuel_used')
    
    # Input data
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    
    best_candidate = None
    max_score = -float('inf')

    # 2. Iterate through unassigned tasks to find the best fit
    for tid in unassigned_tasks:
        idx = tid - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Evaluate all available tugboats for this task
        tug_options = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival_time(k, tid)
            
            # Feasibility check: can it reach within time window?
            earliest_start = max(arrival_time, tw_lower[idx])
            if earliest_start > tw_upper[idx]:
                continue
                
            # Fuel check
            current_fuel = get_tugboat_fuel_used(k)
            # Rough estimate of fuel needed for this task
            estimated_extra_fuel = (problem_state['tugboat_alpha'][k] * tug_hp[k] * task_durations[idx])
            if current_fuel + estimated_extra_fuel > fuel_caps[k]:
                continue
                
            tug_options.append({
                'id': k,
                'arrival': arrival_time,
                'hp': tug_hp[k],
                'wait': max(0, tw_lower[idx] - arrival_time)
            })
            
        if not tug_options:
            continue
            
        # 3. Find the best subset of tugboats (Greedy Horsepower Selection)
        # Sort by arrival time and horsepower efficiency
        tug_options.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        
        for tug in tug_options:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
                
        if current_hp < required_hp:
            continue
            
        # 4. Scoring the candidate
        start_time = max(latest_arrival, tw_lower[idx])
        
        # Heuristic Metric for Instance 31:
        # Penalize: idle time, excessive horsepower, and late starts.
        # Favor: earlier completion to free up tugboats.
        hp_overage = current_hp - required_hp
        time_slack = tw_upper[idx] - start_time
        
        # Specific weights tuned for the "low differentiation" environment
        score = -(start_time * 1.5) - (hp_overage * 0.01) + (time_slack * 0.5)
        
        if score > max_score:
            max_score = score
            best_candidate = {
                'tugs': selected_tugs,
                'task_id': tid,
                'start_time': start_time
            }

    # 5. Return the operator
    if best_candidate:
        # We use AppendTaskOperator as it's more stable for building routes in this context
        op = AppendTaskOperator(
            tugboat_ids=best_candidate['tugs'],
            task_id=best_candidate['task_id'],
            start_time=best_candidate['start_time']
        )
        return op, algorithm_data
    
    return None, algorithm_data
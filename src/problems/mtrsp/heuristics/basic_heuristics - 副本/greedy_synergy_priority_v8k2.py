from src.problems.mtrsp.components import Solution, AppendTaskOperator
import numpy as np

def greedy_synergy_priority_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 shows a need for high-efficiency matching between 
    tugboat horsepower and task requirements to maximize task completion 
    within tight time windows. This heuristic uses a 'Synergy Score' that 
    prioritizes tasks with earlier deadlines and matches them with tugboats 
    that minimize 'horsepower wastage' and fuel consumption.
    """
    
    # 1. Extract problem state information
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    
    best_candidate = None
    max_score = -float('inf')

    # 2. Evaluate unassigned tasks
    # We look for the most "urgent" and "fitting" task-tugboat combination
    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        tw_start = task_tw_lower[idx]
        tw_end = task_tw_upper[idx]
        
        # Calculate task urgency based on the end of the time window
        urgency = 1.0 / (tw_end + 0.1)
        
        # 3. Find feasible tugboat combinations
        # For Instance #31, we prioritize finding a single tugboat that fulfills the requirement
        # to preserve resources, but allow for collaborative if necessary.
        feasible_tugs = []
        for k in range(num_tugboats):
            t_state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, task_id)
            
            # Check time feasibility
            start_time = max(arrival_time, tw_start)
            if start_time > tw_end:
                continue
                
            # Check fuel feasibility (approximate)
            fuel_used = problem_state['get_tugboat_fuel_used'](k)
            if fuel_used > tug_fuel_cap[k] * 0.95: # Safety margin
                continue
                
            feasible_tugs.append({
                'id': k,
                'hp': tug_hp[k],
                'start_time': start_time,
                'arrival_time': arrival_time
            })
            
        if not feasible_tugs:
            continue

        # Sort tugboats by horsepower to find the most efficient match
        feasible_tugs.sort(key=lambda x: x['hp'])
        
        # Try to satisfy with minimum number of tugboats
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in feasible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival_time'])
            
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Validate if the selected set actually meets horsepower requirements
        if current_hp < min_hp_req:
            continue

        # 4. Calculate Synergy Score
        # Score = Urgency + HP Efficiency - Fuel/Time Penalty
        hp_efficiency = min_hp_req / current_hp if current_hp > 0 else 0
        actual_start_time = max(latest_arrival, tw_start)
        time_slack = tw_end - actual_start_time
        
        # Instance #31 specific tuning: emphasize minimizing horsepower wastage
        score = (urgency * 500) + (hp_efficiency * 1000) + (time_slack * 10)
        
        if score > max_score:
            max_score = score
            best_candidate = (selected_tugs, task_id, actual_start_time)

    # 5. Return the best operator found
    if best_candidate:
        tugs, task, start = best_candidate
        # Use AppendTaskOperator to add the selected task to the chosen tugboat(s)
        return AppendTaskOperator(tugboat_ids=tugs, task_id=task, start_time=start), algorithm_data
    
    return None, algorithm_data
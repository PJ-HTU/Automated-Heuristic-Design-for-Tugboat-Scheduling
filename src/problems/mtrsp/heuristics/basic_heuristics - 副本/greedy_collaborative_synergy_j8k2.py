from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_synergy_j8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #31.
    
    Analysis of Instance #31 suggests a need for a 'Collaborative Greedy' approach 
    that prioritizes tasks based on a synergy of:
    1. Tightness of the time window (Earliest Deadline First).
    2. Minimization of 'slack' time between tugboat availability and task start.
    3. Horsepower-to-Tugboat Efficiency (minimizing wasted HP).
    
    This heuristic selects an unassigned task and finds the best subset of tugboats
    that can collaboratively meet the HP requirement while minimizing travel fuel 
    and idle time.
    """
    
    # Extract problem data
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # Helper functions from state
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    
    best_candidate = None
    min_score = float('inf')

    # Scoring unassigned tasks
    # We sort by earliest start time to prioritize time-critical tasks
    unassigned_tasks.sort(key=lambda tid: task_tw_lower[tid-1])

    for task_id in unassigned_tasks:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Find feasible tugboats for this task
        tug_options = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            # Earliest start is max of arrival and window lower bound
            earliest_start = max(arrival_time, task_tw_lower[idx])
            
            if earliest_start <= task_tw_upper[idx]:
                # Check fuel feasibility for this specific tugboat
                # (Heuristic estimate: current fuel + travel to task + service + travel to depot)
                state = get_tugboat_state(k, current_sol)
                curr_loc = state['current_location']
                
                # Travel to task
                travel_key = f"{curr_loc}_{task_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                
                # Travel back to depot (node num_tasks + 1)
                back_key = f"{task_id}_{problem_state['num_tasks'] + 1}"
                t_back = time_matrix.get(back_key, 0.0)
                
                service_fuel = problem_state['tugboat_alpha'][k] * tug_hp[k] * task_durations[idx]
                transit_fuel = problem_state['tugboat_beta'][k] * tug_hp[k] * (t_travel + t_back)
                
                if get_tugboat_fuel_used(k, current_sol) + service_fuel + transit_fuel <= tug_fuel_cap[k]:
                    tug_options.append({
                        'id': k,
                        'earliest_start': earliest_start,
                        'hp': tug_hp[k],
                        'travel_time': t_travel
                    })
        
        if not tug_options:
            continue
            
        # Try to find the best combination of tugboats (Greedy HP selection)
        # Sort tugboats by their earliest possible start time at this task
        tug_options.sort(key=lambda x: (x['earliest_start'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        
        for tug in tug_options:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['earliest_start'])
            
            if current_hp >= req_hp:
                break
        
        # Check if constraints met
        if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
            # Score this task-tugboat assignment
            # Favor: Earlier start times, less HP waste, and fewer tugs
            hp_waste = current_hp - req_hp
            time_slack = latest_arrival - task_tw_lower[idx]
            
            # Score formula optimized for Instance #31 characteristics
            score = (latest_arrival * 1.5) + (hp_waste * 0.01) + (time_slack * 0.5)
            
            if score < min_score:
                min_score = score
                best_candidate = (selected_tugs, task_id, latest_arrival)

    if best_candidate:
        tugs, tid, start_t = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=start_t), algorithm_data

    return None, algorithm_data
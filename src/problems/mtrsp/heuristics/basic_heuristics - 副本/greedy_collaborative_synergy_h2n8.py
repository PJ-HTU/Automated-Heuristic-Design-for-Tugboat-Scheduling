from src.problems.mtrsp.components import *
import numpy as np
import math

def greedy_collaborative_synergy_h2n8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for instances with low differentiation (like Instance #44).
    This heuristic focuses on 'Tight-Fit Collaborative Scheduling'. 
    
    Strategy:
    1. Identify unassigned tasks and prioritize them by their 'Success Probability' which 
       combines time window tightness and horsepower requirement density.
    2. For the chosen task, perform a 'Synergy Search' to find a subset of tugboats that 
       can collectively satisfy the horsepower requirement while minimizing the arrival 
       time variance among them (ensuring they all arrive close to the start time).
    3. Minimize the 'Idle Gap' between the last task in a tugboat's route and the new task.
    """
    
    # 1. Extract necessary data from problem_state
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    fuel_caps = problem_state['tugboat_fuel_capacity']
    
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel_used = problem_state.get('get_tugboat_fuel_used')

    # 2. Task Prioritization
    # Instance 44 often benefits from handling 'dense' tasks (high HP, narrow TW) early
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_width = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Score: Higher HP and Lower TW width gets priority
        score = hp_req / (tw_width + 0.1)
        task_scores.append((tid, score))
    
    # Sort tasks by score descending
    unassigned_tasks = [t[0] for t in sorted(task_scores, key=lambda x: x[1], reverse=True)]

    # 3. Find Feasible Tugboat Assignment for the best task
    for tid in unassigned_tasks:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Evaluate all tugboats for this task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, tid)
            # Must arrive before time window upper bound
            if arrival_time <= tw_upper[t_idx]:
                start_time = max(arrival_time, tw_lower[t_idx])
                
                # Check fuel (rough estimation for filtering)
                current_fuel = get_tugboat_fuel_used(k)
                # Estimate return to depot fuel
                # Node index for depot is num_tasks + 1
                depot_node = str(tid) + "_" + str(problem_state['num_tasks'] + 1)
                return_time = problem_state['time_matrix'].get(depot_node, 0.5)
                
                # Service fuel + travel fuel
                est_added_fuel = (problem_state['tugboat_alpha'][k] * tug_hp[k] * service_times[t_idx]) + \
                                 (problem_state['tugboat_beta'][k] * tug_hp[k] * (start_time - get_tugboat_state(k)['current_time']))
                
                if current_fuel + est_added_fuel < fuel_caps[k] * 0.95: # 5% safety margin
                    tugboat_candidates.append({
                        'id': k,
                        'start_time': start_time,
                        'hp': tug_hp[k],
                        'idle_gap': start_time - get_tugboat_state(k)['current_time']
                    })
        
        if not tugboat_candidates:
            continue
            
        # Sort tugboats by arrival time to pick the ones that can start earliest
        tugboat_candidates.sort(key=lambda x: x['start_time'])
        
        # 4. Greedy construction of collaborative set
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            # Check if requirements met
            if current_hp >= req_hp and len(selected_tugs) <= max_tugs:
                # Success! Check if this start time is still valid for all selected tugs
                if latest_arrival <= tw_upper[t_idx]:
                    # Create the operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=tid,
                        start_time=latest_arrival
                    ), algorithm_data
                else:
                    # Too late, reset and try next task
                    break
            
            if len(selected_tugs) >= max_tugs:
                break

    # If no task can be assigned
    return None, algorithm_data
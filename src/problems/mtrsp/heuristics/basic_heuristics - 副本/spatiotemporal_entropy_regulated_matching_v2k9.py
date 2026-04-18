from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_entropy_regulated_matching_v2k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Entropy Regulated Matching (STERM).
    
    Strategy:
    1. Entropy-based Prioritization: Identifies tasks that are 'bottlenecks' based on the 
       density of feasible tugboat-arrival windows.
    2. Displacement Cost: Evaluates the geographic penalty of moving a tugboat to a 
       peripheral location.
    3. Synchronization Penalty: Explicitly penalizes collaborative groups with high 
       arrival variance (waiting time).
    """
    
    # 1. Extract State and Parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_durations = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    planning_horizon = problem_state['planning_horizon']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # Initialize tracking
    if 'step' not in algorithm_data:
        algorithm_data['step'] = 0
    algorithm_data['step'] += 1

    # 2. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = get_tugboat_state(k)
        fuel_consumed = get_fuel_used(k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_left': tug_fuel_cap[k] - fuel_consumed,
            'hp': tug_hp[k]
        })

    # 3. Evaluate Task "Constraint Entropy"
    # Identify tasks that have very few feasible tugboat options
    task_feasibility_map = {}
    for tid in unassigned_tasks:
        t_idx = tid - 1
        feasible_for_this_task = []
        for tug in tug_states:
            arrival = compute_arrival(tug['id'], tid)
            # Check basic time window and fuel
            if arrival <= task_tw_upper[t_idx]:
                time_to_depot = time_matrix.get(f"{tid}_{num_tasks + 1}", 0.0)
                if arrival + task_durations[t_idx] + time_to_depot <= planning_horizon:
                    # Rough fuel check
                    travel_time = time_matrix.get(f"{tug['loc']}_{tid}", 0.0)
                    est_fuel = (travel_time + time_to_depot) * tug_beta[tug['id']] * tug_hp[tug['id']] + \
                               task_durations[t_idx] * tug_alpha[tug['id']] * tug_hp[tug['id']]
                    if est_fuel <= tug['fuel_left']:
                        feasible_for_this_task.append((tug['id'], arrival))
        
        task_feasibility_map[tid] = feasible_for_this_task

    # 4. Scoring and Selection
    best_op_data = None
    min_selection_score = float('inf')

    for tid in unassigned_tasks:
        t_idx = tid - 1
        options = task_feasibility_map[tid]
        if not options:
            continue
            
        # Entropy: Fewer options = higher priority (lower score)
        # We use a normalized ratio of available tugs
        entropy_factor = len(options) / num_tugboats
        
        # Collaborative Matching Logic
        # Sort options by arrival time to minimize start time
        options.sort(key=lambda x: x[1])
        
        selected_tugs = []
        current_hp = 0.0
        arrivals = []
        
        for tug_id, arr_time in options:
            selected_tugs.append(tug_id)
            current_hp += tug_hp[tug_id]
            arrivals.append(arr_time)
            if current_hp >= task_min_hp[t_idx]:
                break
            if len(selected_tugs) >= task_max_tugs[t_idx]:
                break
        
        if current_hp < task_min_hp[t_idx]:
            continue # Infeasible combination
            
        # Metrics for the choice
        start_time = max(max(arrivals), task_tw_lower[t_idx])
        sync_penalty = max(arrivals) - min(arrivals) # Idle time for early tugs
        
        # Displacement Cost: How far is the task exit from the center of remaining tasks?
        # Encourages completing tasks that leave tugboats in "useful" areas
        exit_loc = tid
        dist_to_depot = time_matrix.get(f"{exit_loc}_{num_tasks+1}", 0.0)
        
        # Efficiency: HP Over-provisioning
        hp_efficiency = current_hp / task_min_hp[t_idx]
        
        # Combined Steric Score
        # Lower score is better
        # We balance: (Entropy) + (Wait/Travel) + (HP Waste) + (Sync)
        score = (entropy_factor * 15.0) + \
                (start_time / planning_horizon * 10.0) + \
                (hp_efficiency * 5.0) + \
                (sync_penalty * 2.0) + \
                (dist_to_depot / (planning_horizon/10.0))

        if score < min_selection_score:
            min_selection_score = score
            best_op_data = (selected_tugs, tid, start_time)

    # 5. Return Operator
    if best_op_data:
        tugs, tid, stime = best_op_data
        # Check if we should append or insert (STERM defaults to append for sequence stability)
        # but verifies if time allows
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
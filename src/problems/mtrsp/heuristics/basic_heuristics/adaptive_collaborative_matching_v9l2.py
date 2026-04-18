from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def adaptive_collaborative_matching_v9l2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Adaptive Collaborative Matching Heuristic (ACM).
    
    This heuristic improves stability by:
    1. Using a 'Relative Urgency' metric that scales with the planning horizon.
    2. Implementing an efficiency-first HP matching strategy to preserve heavy tugboats.
    3. Introducing 'Opportunity Cost' based on tugboat idle time and remaining horizon.
    4. Dynamically balancing spatial costs and temporal urgency.
    """
    
    # 1. Extract environment and state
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

    # 2. Dynamic Normalization and Statistics
    avg_service = problem_state.get('avg_service_duration', 1.0)
    time_progress = problem_state.get('time_progress', 0.0)
    # Factor that increases as we approach the end of the horizon
    horizon_pressure = time_progress / planning_horizon if planning_horizon > 0 else 0
    
    best_candidate = None
    min_global_score = float('inf')

    # Heuristic Weights
    w_travel = 1.0
    w_wait = 0.4
    w_efficiency = 0.6  # Penalty for HP mismatch
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Relative Urgency: [0, 1] scale. 1 is extremely urgent.
        # Uses the distance between current time and the latest possible start.
        slack = max(0.001, task_tw_upper[t_idx] - time_progress)
        urgency = 1.0 - (slack / planning_horizon)
        urgency_weight = 2.0 + (horizon_pressure * 2.0) # Urgency matters more later in the day

        feasible_tugs = []
        for k_id in range(num_tugboats):
            state = get_tugboat_state(k_id)
            arrival_time = compute_arrival(k_id, task_id)
            
            # Time Window Feasibility
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            # Planning Horizon Feasibility (including return to depot)
            finish_time = earliest_start + duration
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # Fuel Feasibility
            current_fuel = get_fuel_used(k_id)
            curr_loc = state['current_location']
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_fuel = travel_time * tug_beta[k_id] * tug_hp[k_id]
            service_fuel = duration * tug_alpha[k_id] * tug_hp[k_id]
            return_fuel = time_to_depot * tug_beta[k_id] * tug_hp[k_id]
            
            # Estimated fuel if we add this task
            if curr_loc == 0:
                proj_fuel = travel_fuel + service_fuel + return_fuel
            else:
                old_ret_fuel = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0) * tug_beta[k_id] * tug_hp[k_id]
                proj_fuel = current_fuel - old_ret_fuel + travel_fuel + service_fuel + return_fuel
            
            if proj_fuel > tug_fuel_cap[k_id]:
                continue
                
            # Tug-specific scoring
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            
            # Efficiency: How well does this tug's HP fit the task's individual tug share?
            target_hp_per_tug = req_hp / max_t
            hp_mismatch = abs(tug_hp[k_id] - target_hp_per_tug) / max(1, target_hp_per_tug)
            
            tug_score = (w_travel * travel_time) + (w_wait * wait_time) + (w_efficiency * hp_mismatch)
            
            feasible_tugs.append({
                'id': k_id, 
                'score': tug_score, 
                'arrival': arrival_time,
                'hp': tug_hp[k_id]
            })
            
        if not feasible_tugs:
            continue
            
        # Collaborative Selection Strategy:
        # Refined Logic: Prioritize combinations that satisfy HP with minimum excess to preserve large tugs for harder tasks
        # We use a greedy approach that sorts by score but breaks ties with smaller HP
        feasible_tugs.sort(key=lambda x: (x['score'], x['hp']))
        
        selected_tugs = []
        accumulated_hp = 0.0
        latest_arrival = 0.0
        
        # Heuristic search for the best subset among feasible tugs for this specific task
        # To avoid combinatorial explosion, we use the sorted efficiency list
        for tug_info in feasible_tugs:
            selected_tugs.append(tug_info['id'])
            accumulated_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            
            # If we met the HP requirement, check if we can optimize by removing the bulkiest/most expensive tug in the set
            if accumulated_hp >= req_hp:
                # Try to prune the selection: if we have more than 1 tug, see if removing the one with the highest HP still satisfies requirement
                while len(selected_tugs) > 1:
                    # Find tug in selected_tugs with max HP
                    max_hp_tug_idx = -1
                    max_hp_val = -1
                    for i, t_id in enumerate(selected_tugs):
                        if tug_hp[t_id] > max_hp_val:
                            max_hp_val = tug_hp[t_id]
                            max_hp_tug_idx = i
                    
                    if accumulated_hp - max_hp_val >= req_hp:
                        accumulated_hp -= max_hp_val
                        selected_tugs.pop(max_hp_tug_idx)
                        # Recalculate latest arrival if necessary
                        latest_arrival = 0.0
                        for t_id in selected_tugs:
                            # Re-find arrival from feasible_tugs list
                            for f_tug in feasible_tugs:
                                if f_tug['id'] == t_id:
                                    latest_arrival = max(latest_arrival, f_tug['arrival'])
                                    break
                    else:
                        break
                break
            if len(selected_tugs) >= max_t:
                break
        
        # Check if selection is valid
        if accumulated_hp >= req_hp and len(selected_tugs) <= max_t:
            final_start = max(latest_arrival, task_tw_lower[t_idx])
            
            # Task Score Calculation
            avg_tug_score = sum(t['score'] for t in feasible_tugs if t['id'] in selected_tugs) / len(selected_tugs)
            
            # Final ranking score: lower is better
            # We subtract urgency (scaled by planning horizon) to prioritize tighter windows
            combined_score = avg_tug_score - (urgency * urgency_weight)
            
            if combined_score < min_global_score:
                min_global_score = combined_score
                best_candidate = (selected_tugs, task_id, final_start)

    if best_candidate:
        tugs, tid, stime = best_candidate
        return AppendTaskOperator(tugboat_ids=tugs, task_id=tid, start_time=stime), algorithm_data

    return None, algorithm_data
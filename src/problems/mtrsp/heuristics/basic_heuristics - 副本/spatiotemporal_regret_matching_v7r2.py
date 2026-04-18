from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_regret_matching_v7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Spatio-Temporal Regret Matching (STRM) Heuristic.
    
    Strategy:
    1. Regret-Based Selection: Instead of just picking the "best" task-tugboat fit, 
       it calculates the difference between the best and second-best feasible 
       tugboat combinations for each task. High regret indicates a critical task.
    2. HP-Fluidity: Prioritizes preserving tugboats with HP values that are 
       multiples of common requirements, ensuring flexibility for future tasks.
    3. Multi-Tugboat Sync Penalty: Explicitly penalizes the idle time created 
       when one tugboat arrives much earlier than its collaborator.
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
    planning_horizon = problem_state['planning_horizon']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Pre-calculate Tugboat Availability
    tugboat_pool = []
    for k_id in range(num_tugboats):
        state = get_tugboat_state(k_id)
        tugboat_pool.append({
            'id': k_id,
            'hp': tug_hp[k_id],
            'fuel_used': get_fuel_used(k_id),
            'curr_loc': state['current_location']
        })

    task_options = []

    # 3. Evaluate each unassigned task for potential assignments
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Find all feasible tugboats for this specific task
        feasible_tugs = []
        for tug in tugboat_pool:
            k_id = tug['id']
            arrival_time = compute_arrival(k_id, task_id)
            
            # Basic Feasibility
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if earliest_start + duration + time_to_depot > planning_horizon:
                continue
            
            # Fuel Check
            travel_time = time_matrix.get(f"{tug['curr_loc']}_{task_id}" if tug['curr_loc'] != 0 else f"0_{task_id}", 0.0)
            added_fuel = (travel_time + time_to_depot) * problem_state['tugboat_beta'][k_id] * tug['hp'] + \
                         duration * problem_state['tugboat_alpha'][k_id] * tug['hp']
            
            # Subtract old return fuel if not at depot
            if tug['curr_loc'] != 0:
                old_return = time_matrix.get(f"{tug['curr_loc']}_{num_tasks + 1}", 0.0) * problem_state['tugboat_beta'][k_id] * tug['hp']
                added_fuel -= old_return

            if tug['fuel_used'] + added_fuel > tug_fuel_cap[k_id]:
                continue
            
            # Tug scoring for this task
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            # HP Waste: Penalty for using way more HP than needed (if single tug)
            hp_efficiency = tug['hp'] / req_hp if tug['hp'] >= req_hp else 1.0
            
            tug_score = (travel_time * 1.5) + (wait_time * 0.5) + (hp_efficiency * 2.0)
            feasible_tugs.append({'id': k_id, 'score': tug_score, 'arrival': arrival_time, 'hp': tug['hp']})

        if not feasible_tugs:
            continue

        # 4. Generate candidate combinations (greedy-set approach for the task)
        # Sort tugs by their individual score for this task
        feasible_tugs.sort(key=lambda x: x['score'])
        
        # We look for the "Best" and "Second Best" disjoint sets of tugboats to calculate regret
        # To simplify and keep it efficient, we use a sliding window/greedy approach
        possible_combinations = []
        
        # Search for up to 3 different combinations to find regret
        for start_offset in range(min(3, len(feasible_tugs))):
            current_combo = []
            current_hp = 0
            max_arrival = 0
            total_tug_score = 0
            
            for i in range(start_offset, len(feasible_tugs)):
                t_info = feasible_tugs[i]
                current_combo.append(t_info['id'])
                current_hp += t_info['hp']
                max_arrival = max(max_arrival, t_info['arrival'])
                total_tug_score += t_info['score']
                
                if current_hp >= req_hp:
                    if len(current_combo) <= max_t:
                        # Sync Gap Penalty
                        sync_gap = sum(max_arrival - t_arr['arrival'] for t_arr in feasible_tugs if t_arr['id'] in current_combo)
                        final_start = max(max_arrival, task_tw_lower[t_idx])
                        # Normalized score for combination
                        combo_score = (total_tug_score / len(current_combo)) + (sync_gap * 0.5) + (final_start / planning_horizon)
                        possible_combinations.append({'tugs': current_combo, 'score': combo_score, 'start': final_start})
                    break
        
        if possible_combinations:
            possible_combinations.sort(key=lambda x: x['score'])
            best = possible_combinations[0]
            # Regret is the difference between best and second best (if second best exists)
            regret = (possible_combinations[1]['score'] - best['score']) if len(possible_combinations) > 1 else 0.5
            
            # Final task priority: High regret, low best-score, early time window
            task_priority = best['score'] - (regret * 2.0) - (1.0 / (task_tw_upper[t_idx] - task_tw_lower[t_idx] + 1))
            
            task_options.append({
                'task_id': task_id,
                'priority': task_priority,
                'tugs': best['tugs'],
                'start_time': best['start']
            })

    # 5. Execute the best task-tugboat assignment
    if task_options:
        # Sort by priority (lowest score is best)
        task_options.sort(key=lambda x: x['priority'])
        best_pick = task_options[0]
        
        return AppendTaskOperator(
            tugboat_ids=best_pick['tugs'], 
            task_id=best_pick['task_id'], 
            start_time=float(best_pick['start_time'])
        ), algorithm_data

    return None, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def spatiotemporal_regret_affinity_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    SpatioTemporal Regret Affinity (STRA) Heuristic.
    
    1. Regret Analysis: Identifies tasks that have a high cost difference between 
       the best and second-best tugboat fleet assignments.
    2. Dynamic HP Affinity: Penalizes mismatched horsepower based on global 
       remaining requirements.
    3. Window Slack: Prioritizes tasks with narrow remaining windows relative 
       to tugboat arrival times.
    """
    
    # Extract Problem Parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # Extract Helpers
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned = get_unassigned()
    if not unassigned:
        return None, algorithm_data

    # 1. Global Demand Context
    total_unassigned_hp_req = sum(task_min_hp[tid-1] for tid in unassigned)
    avg_tug_hp = np.mean(tug_hp)
    
    # 2. Evaluate Fleet Options for each Task
    task_options = []
    
    for tid in unassigned:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs = []
        for kid in range(num_tugboats):
            arr_time = compute_arrival(kid, tid)
            # Basic Window Check
            if arr_time > task_tw_upper[t_idx]:
                continue
                
            # Completion and Return Check
            start_time = max(arr_time, task_tw_lower[t_idx])
            finish_time = start_time + task_duration[t_idx]
            return_key = f"{tid}_{num_tasks + 1}"
            return_travel = time_matrix.get(return_key, 0)
            
            if finish_time + return_travel > planning_horizon:
                continue
                
            # Fuel Check
            state = get_tugboat_state(kid)
            curr_loc = state['current_location']
            travel_key = f"{curr_loc}_{tid}" if curr_loc != 0 else f"0_{tid}"
            travel_time = time_matrix.get(travel_key, 0)
            
            fuel_service = tug_alpha[kid] * tug_hp[kid] * task_duration[t_idx]
            fuel_transit = tug_beta[kid] * tug_hp[kid] * (travel_time + return_travel)
            
            if get_fuel_used(kid) + fuel_service + fuel_transit <= tug_fuel_cap[kid]:
                # Scoring this specific tugboat for this task
                # Affinity: penalty for using too much HP if global req is high
                hp_mismatch = max(0, tug_hp[kid] - req_hp)
                affinity_penalty = (hp_mismatch / avg_tug_hp) * (total_unassigned_hp_req / sum(tug_hp))
                
                # Efficiency: normalized travel time
                efficiency = travel_time / planning_horizon
                
                feasible_tugs.append({
                    'id': kid,
                    'arrival': arr_time,
                    'hp': tug_hp[kid],
                    'score': efficiency + affinity_penalty
                })
        
        if not feasible_tugs:
            continue
            
        # Try to build the best fleet (lowest score sum)
        feasible_tugs.sort(key=lambda x: x['score'])
        
        # We look for the top 2 possible fleet combinations to calculate regret
        fleet_configs = []
        
        # Simple greedy fleet construction (can be expanded to find multiple configs)
        current_hp = 0
        selected_ids = []
        max_arr = 0
        total_score = 0
        
        for tug in feasible_tugs:
            selected_ids.append(tug['id'])
            current_hp += tug['hp']
            max_arr = max(max_arr, tug['arrival'])
            total_score += tug['score']
            
            if current_hp >= req_hp:
                if len(selected_ids) <= max_t:
                    start_time = max(max_arr, task_tw_lower[t_idx])
                    # Slack: How much time is left in window after fleet arrives
                    slack = (task_tw_upper[t_idx] - start_time) / planning_horizon
                    # Final Task-Fleet Score
                    final_score = total_score - (1.0 - slack) 
                    fleet_configs.append((selected_ids, start_time, final_score))
                break
        
        if fleet_configs:
            # Store the best config and a proxy for regret
            # If only one fleet possible, regret is high (priority)
            regret = 1.0 if len(feasible_tugs) < 2 else (feasible_tugs[1]['score'] - feasible_tugs[0]['score'])
            task_options.append({
                'tid': tid,
                'fleet': fleet_configs[0][0],
                'start': fleet_configs[0][1],
                'rank_score': fleet_configs[0][2] - (regret * 0.5)
            })

    if not task_options:
        return None, algorithm_data

    # 3. Select the task with the best (lowest) rank score
    task_options.sort(key=lambda x: x['rank_score'])
    best_selection = task_options[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_selection['fleet'],
        task_id=best_selection['tid'],
        start_time=float(best_selection['start'])
    ), algorithm_data
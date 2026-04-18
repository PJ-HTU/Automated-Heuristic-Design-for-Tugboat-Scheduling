from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def horizon_aware_synergy_matching_q7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Horizon-Aware Synergy Matching (HASM).
    
    Synthesizes Parent A's HP-efficiency logic with Parent B's temporal urgency 
    and fuel-delta accounting.
    
    Strategy:
    1. Calculate 'Horizon Pressure' to dynamically adjust objective weights.
    2. For each unassigned task, identify feasible tugboats based on time windows 
       and a high-fidelity fuel consumption estimate (including the return-to-depot leg).
    3. Rank tugboats using a 'Synergy Score' that penalizes HP-overage early on 
       but prioritizes raw task completion as time runs out.
    4. Select the optimal team and task combination that minimizes global opportunity cost.
    """
    
    # 1. Extract State and Parameters
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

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
    
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival = problem_state['compute_arrival_time']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    time_progress = problem_state.get('time_progress', 0.0)
    horizon_pressure = time_progress / planning_horizon if planning_horizon > 0 else 0
    
    # 2. Dynamic Weight Calibration
    # As horizon pressure increases, we care more about urgency and less about HP efficiency
    w_urgency = 1.0 + (horizon_pressure * 3.0)
    w_hp_efficiency = 1.5 * (1.0 - horizon_pressure)
    w_travel = 1.0
    w_wait = 0.5
    
    best_overall_candidate = None
    min_combined_cost = float('inf')

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        duration = task_durations[t_idx]
        
        # Calculate Task Urgency (Parent B style)
        slack = max(0.01, task_tw_upper[t_idx] - time_progress)
        urgency_score = 1.0 - (slack / planning_horizon)
        
        feasible_tugs = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival(k, task_id)
            
            # Time Window Check
            earliest_start = max(arrival_time, task_tw_lower[t_idx])
            if earliest_start > task_tw_upper[t_idx]:
                continue
            
            # Horizon & Return Check
            finish_time = earliest_start + duration
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if finish_time + time_to_depot > planning_horizon:
                continue
                
            # Delta Fuel Check (Parent B logic)
            current_fuel = get_fuel_used(k)
            curr_loc = state['current_location']
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            
            travel_fuel = travel_time * tug_beta[k] * tug_hp[k]
            service_fuel = duration * tug_alpha[k] * tug_hp[k]
            return_fuel = time_to_depot * tug_beta[k] * tug_hp[k]
            
            # Calculate projected fuel by removing the old return trip cost
            if curr_loc == 0:
                proj_fuel = travel_fuel + service_fuel + return_fuel
            else:
                old_ret_fuel = time_matrix.get(f"{curr_loc}_{num_tasks + 1}", 0.0) * tug_beta[k] * tug_hp[k]
                proj_fuel = current_fuel - old_ret_fuel + travel_fuel + service_fuel + return_fuel
                
            if proj_fuel > tug_fuel_cap[k]:
                continue
            
            # Individual Tug Quality (Parent A synergy + Parent B scoring)
            wait_time = max(0, task_tw_lower[t_idx] - arrival_time)
            # Penalize using a massive tug for a small portion of the task
            target_hp_contribution = req_hp / max_t
            hp_waste = max(0, tug_hp[k] - target_hp_contribution) / max(1, target_hp_contribution)
            
            tug_quality_score = (w_travel * travel_time) + (w_wait * wait_time) + (w_hp_efficiency * hp_waste)
            
            feasible_tugs.append({
                'id': k,
                'score': tug_quality_score,
                'arrival': arrival_time,
                'hp': tug_hp[k]
            })
            
        if not feasible_tugs:
            continue
            
        # 3. Team Selection (Greedy Synergy)
        # Sort tugs by their quality score for this specific task
        feasible_tugs.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        team_hp = 0.0
        latest_arrival = 0.0
        team_score_sum = 0.0
        
        for tug_info in feasible_tugs:
            selected_tugs.append(tug_info['id'])
            team_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            team_score_sum += tug_info['score']
            
            if team_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
                
        # 4. Final Validation and Global Candidate Ranking
        if team_hp >= req_hp and len(selected_tugs) <= max_t:
            avg_team_score = team_score_sum / len(selected_tugs)
            start_time = max(latest_arrival, task_tw_lower[t_idx])
            
            # Global score: lower is better. 
            # Subtract urgency to prioritize tasks that are about to expire.
            combined_task_score = avg_team_score - (urgency_score * w_urgency)
            
            if combined_task_score < min_combined_cost:
                min_combined_cost = combined_task_score
                best_overall_candidate = {
                    'tugs': selected_tugs,
                    'task_id': task_id,
                    'start_time': start_time
                }

    # 5. Execute Best Operator
    if best_overall_candidate:
        return AppendTaskOperator(
            tugboat_ids=best_overall_candidate['tugs'],
            task_id=best_overall_candidate['task_id'],
            start_time=best_overall_candidate['start_time']
        ), algorithm_data
        
    return None, algorithm_data
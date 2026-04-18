from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_opportunity_cost_z7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Opportunity Cost (STOC) Heuristic.
    
    Strategy:
    1. Opportunity Cost: Evaluates task assignments based on the fraction of remaining 
       tugboat 'reach' (time/fuel) consumed.
    2. Dynamic HP Balancing: Prioritizes preserving high-HP tugboats if many 
       high-HP unassigned tasks remain.
    3. Regret-inspired logic: Focuses on tasks that have limited feasible tugboat combinations.
    """
    
    # 1. Extract State
    current_solution = problem_state['current_solution']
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

    # 2. Global Statistics for Opportunity Cost
    total_unassigned_hp_req = sum(task_min_hp[t-1] for t in unassigned_tasks)
    avg_fuel_remaining = 0.0
    tug_states = {}
    for k in range(num_tugboats):
        state = get_tugboat_state(k)
        fuel_consumed = get_fuel_used(k)
        remaining_fuel = tug_fuel_cap[k] - fuel_consumed
        remaining_time = max(0, planning_horizon - state['current_time'])
        tug_states[k] = {
            'loc': state['current_location'],
            'time': state['current_time'],
            'rem_fuel': remaining_fuel,
            'rem_time': remaining_time
        }
        avg_fuel_remaining += remaining_fuel
    
    # 3. Candidate Evaluation
    task_candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Identify all feasible tugboats for this task
        feasible_tugs_for_task = []
        for k in range(num_tugboats):
            arrival = compute_arrival(k, task_id)
            start_time = max(arrival, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if start_time > task_tw_upper[t_idx]:
                continue
            
            duration = task_durations[t_idx]
            finish_time = start_time + duration
            time_to_depot = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            
            if finish_time + time_to_depot > planning_horizon:
                continue
            
            # Fuel check
            curr_loc = tug_states[k]['loc']
            travel_time = time_matrix.get(f"{curr_loc}_{task_id}", 0.0)
            added_fuel = (travel_time * tug_beta[k] * tug_hp[k]) + (duration * tug_alpha[k] * tug_hp[k])
            
            # Ensure return to depot is possible
            return_fuel = time_to_depot * tug_beta[k] * tug_hp[k]
            if added_fuel + return_fuel > tug_states[k]['rem_fuel']:
                continue
                
            # Scoring this specific tugboat for this task
            # 1. Temporal Opportunity Cost: fraction of remaining time used
            time_cost = (travel_time + duration) / (tug_states[k]['rem_time'] + 0.01)
            
            # 2. HP Matching: Penalize using heavy tugboats for light tasks if global HP demand is high
            hp_waste_factor = 1.0
            if tug_hp[k] > req_hp and total_unassigned_hp_req > 0:
                hp_waste_factor = 1.0 + (tug_hp[k] - req_hp) / req_hp
            
            tug_score = time_cost * hp_waste_factor
            feasible_tugs_for_task.append({
                'id': k,
                'score': tug_score,
                'arrival': arrival,
                'hp': tug_hp[k]
            })
            
        if not feasible_tugs_for_task:
            continue
            
        # Determine best tugboat combination for this task
        feasible_tugs_for_task.sort(key=lambda x: x['score'])
        
        selected_tugs = []
        current_hp = 0.0
        max_arrival = 0.0
        total_tug_score = 0.0
        
        for t_info in feasible_tugs_for_task:
            selected_tugs.append(t_info['id'])
            current_hp += t_info['hp']
            max_arrival = max(max_arrival, t_info['arrival'])
            total_tug_score += t_info['score']
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_t:
                break
                
        if current_hp >= req_hp:
            final_start = max(max_arrival, task_tw_lower[t_idx])
            # Task priority score: 
            # Lower total_tug_score is better (less opportunity cost)
            # Subtract urgency to prioritize tasks nearing deadline
            urgency = (planning_horizon - (task_tw_upper[t_idx] - final_start)) / planning_horizon
            
            # Regret: how many other tugboats could have done this?
            # If few tugboats are feasible, increase priority
            flexibility = len(feasible_tugs_for_task) / num_tugboats
            
            task_priority = (total_tug_score / len(selected_tugs)) - (urgency * 1.5) + (flexibility * 0.5)
            
            task_candidates.append({
                'tugs': selected_tugs,
                'task_id': task_id,
                'start_time': final_start,
                'priority': task_priority
            })

    # 4. Select Best Candidate
    if not task_candidates:
        return None, algorithm_data
        
    # Sort by priority (ascending because lower score is better)
    task_candidates.sort(key=lambda x: x['priority'])
    best = task_candidates[0]
    
    # 5. Return Operator
    operator = AppendTaskOperator(
        tugboat_ids=best['tugs'],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    return operator, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np
from typing import List, Dict, Union, Tuple

def robust_synergy_scheduler_f9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A robust greedy heuristic that prioritizes task synergy while strictly enforcing 
    fuel capacity, planning horizon, and multi-tugboat constraints.
    """
    
    # 1. Extract state information
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks'](current_sol)
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Extract Problem Parameters
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    num_tugs = problem_state['num_tugboats']
    num_tasks = problem_state['num_tasks']

    best_task_id = -1
    best_tug_group = []
    best_start_time = -1
    best_score = float('inf')

    # 3. Evaluate each unassigned task
    for tid in unassigned_tasks:
        t_idx = tid - 1
        
        # Pre-calculate task metrics
        intensity = task_min_hp[t_idx] / (max(tug_hp) if tug_hp else 1.0)
        
        # Gather all tugboats that can reach the task before its window closes
        tug_candidates = []
        for k in range(num_tugs):
            arrival_time = problem_state['compute_arrival_time'](k, tid, current_sol)
            if arrival_time <= task_tw_upper[t_idx]:
                tug_candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k]
                })
        
        # Sort tugboats by arrival time to minimize idle time
        tug_candidates.sort(key=lambda x: x['arrival'])
        
        # Try to build a feasible group of tugboats
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = task_tw_lower[t_idx]
        
        for cand in tug_candidates:
            k_id = cand['id']
            selected_tugs.append(k_id)
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['arrival'])
            
            # Check if current group meets HP and Tug count requirements
            if current_hp >= task_min_hp[t_idx]:
                if len(selected_tugs) <= task_max_tugs[t_idx]:
                    
                    # FEASIBILITY CHECK BLOCK
                    group_feasible = True
                    finish_time = earliest_possible_start + task_service_time[t_idx]
                    
                    # 1. Check Planning Horizon (C8)
                    if finish_time > planning_horizon:
                        group_feasible = False
                    
                    if group_feasible:
                        # 2. Check individual tugboat constraints (Fuel & Return Trip)
                        for tug_id in selected_tugs:
                            # Calculate return trip time
                            # Node num_tasks + 1 is the depot
                            return_key = f"{tid}_{num_tasks + 1}"
                            t_return = time_matrix.get(return_key, 0.0)
                            
                            if finish_time + t_return > planning_horizon:
                                group_feasible = False
                                break
                            
                            # Calculate Fuel Consumption (C11)
                            # current_fuel + service_fuel + return_transit_fuel
                            current_fuel = problem_state['get_tugboat_fuel_used'](tug_id, current_sol)
                            service_fuel = tug_alpha[tug_id] * tug_hp[tug_id] * task_service_time[t_idx]
                            return_transit_fuel = tug_beta[tug_id] * tug_hp[tug_id] * t_return
                            
                            if current_fuel + service_fuel + return_transit_fuel > tug_fuel_cap[tug_id]:
                                group_feasible = False
                                break
                    
                    if group_feasible:
                        # Scoring: Priority to urgency, then resource intensity
                        # Lower score is better
                        urgency_score = earliest_possible_start 
                        intensity_bonus = intensity * 5.0
                        score = urgency_score - intensity_bonus
                        
                        if score < best_score:
                            best_score = score
                            best_task_id = tid
                            best_tug_group = list(selected_tugs)
                            best_start_time = earliest_possible_start
                    
                    # If we found a group but it was infeasible or not the best, 
                    # we continue adding tugboats only if we haven't hit the limit
                    if len(selected_tugs) >= task_max_tugs[t_idx]:
                        break
                else:
                    # Exceeded max tugs, this task cannot be served by this specific sequence
                    break

    # 4. Execution
    if best_task_id != -1:
        return AppendTaskOperator(
            tugboat_ids=best_tug_group,
            task_id=best_task_id,
            start_time=best_start_time
        ), algorithm_data

    return None, algorithm_data
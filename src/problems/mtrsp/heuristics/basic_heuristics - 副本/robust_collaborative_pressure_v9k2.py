from src.problems.mtrsp.components import *
import math
import random
from typing import List, Dict, Union, Tuple

def robust_collaborative_pressure_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator, None], dict]:
    """
    A robust heuristic that prioritizes high-pressure tasks while strictly enforcing 
    feasibility constraints for collaborative assignments.
    
    Fixes:
    - Synchronized start times for all tugboats in a collaborative task.
    - Strict fuel capacity validation including return-to-base buffer.
    - Time window validation against the synchronized start time.
    """
    
    # Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    t_s = problem_state['task_service_time']
    hp_k = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Task Selection based on 'Pressure' (Horsepower / Window Width)
    scored_tasks = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window = max(0.01, b_s[idx] - a_s[idx])
        pressure = task_min_hp[idx] / window
        scored_tasks.append((pressure, tid))
    
    # Sort descending and pick from top candidates for stochastic variety
    scored_tasks.sort(key=lambda x: x[0], reverse=True)
    candidates = [t[1] for t in scored_tasks[:min(5, len(scored_tasks))]]
    random.shuffle(candidates)

    for target_task_id in candidates:
        target_idx = target_task_id - 1
        
        # 2. Evaluate all tugboats for this specific task
        potential_tugs = []
        for k in range(num_tugboats):
            state = problem_state['get_tugboat_state'](k)
            arrival_time = problem_state['compute_arrival_time'](k, target_task_id)
            
            # Individual feasibility check (can this tugboat even reach the task in time?)
            if arrival_time <= b_s[target_idx]:
                curr_loc = state['current_location']
                # Calculate fuel: current + travel to task + service + return to depot
                travel_t = time_matrix.get(f"{curr_loc}_{target_task_id}", 1000.0)
                return_t = time_matrix.get(f"{target_task_id}_{num_tasks + 1}", 1000.0)
                
                fuel_needed = (problem_state['get_tugboat_fuel_used'](k) + 
                               (beta_k[k] * hp_k[k] * travel_t) + 
                               (alpha_k[k] * hp_k[k] * t_s[target_idx]) + 
                               (beta_k[k] * hp_k[k] * return_t))
                
                if fuel_needed <= fuel_cap[k]:
                    potential_tugs.append({
                        'id': k,
                        'hp': hp_k[k],
                        'arrival': arrival_time,
                        'cost_eff': (beta_k[k] * hp_k[k] * travel_t) / hp_k[k]
                    })
        
        if not potential_tugs:
            continue

        # 3. Try to build a valid collaborative group
        # Sort by cost efficiency (marginal fuel per HP)
        potential_tugs.sort(key=lambda x: x['cost_eff'])
        
        selected_ids = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for tug in potential_tugs:
            selected_ids.append(tug['id'])
            current_hp += tug['hp']
            max_arrival = max(max_arrival, tug['arrival'])
            
            # Check if requirements met
            if current_hp >= task_min_hp[target_idx] and len(selected_ids) <= task_max_tugs[target_idx]:
                # Synchronized start time
                final_start = max(max_arrival, a_s[target_idx])
                
                # Final strict feasibility check
                if final_start <= b_s[target_idx] and (final_start + t_s[target_idx]) <= planning_horizon:
                    return AppendTaskOperator(
                        tugboat_ids=selected_ids,
                        task_id=target_task_id,
                        start_time=final_start
                    ), algorithm_data
            
            if len(selected_ids) >= task_max_tugs[target_idx]:
                break

    # 4. Fallback: Simple Greedy for any feasible task-tugboat pair
    for tid in unassigned_tasks:
        idx = tid - 1
        for k in range(num_tugboats):
            arr = problem_state['compute_arrival_time'](k, tid)
            start = max(arr, a_s[idx])
            
            if start <= b_s[idx] and (start + t_s[idx]) <= planning_horizon:
                # Check fuel for fallback
                curr_loc = problem_state['get_tugboat_state'](k)['current_location']
                travel_t = time_matrix.get(f"{curr_loc}_{tid}", 1000.0)
                return_t = time_matrix.get(f"{tid}_{num_tasks + 1}", 1000.0)
                fuel_needed = (problem_state['get_tugboat_fuel_used'](k) + 
                               (beta_k[k] * hp_k[k] * (travel_t + return_t)) + 
                               (alpha_k[k] * hp_k[k] * t_s[idx]))
                
                if fuel_needed <= fuel_cap[k] and hp_k[k] >= task_min_hp[idx]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=tid, start_time=start), algorithm_data

    return None, algorithm_data
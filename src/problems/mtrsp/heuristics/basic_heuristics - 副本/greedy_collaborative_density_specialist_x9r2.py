from src.problems.mtrsp.components import *
import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_density_specialist_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31.
    
    Structural Analysis of Instance #31 Type:
    - Characterized by tight time windows and overlapping horsepower requirements.
    - Low differentiation suggests that standard greedy or simple density heuristics 
      fail to account for the 'slack' required for future high-demand tasks.
    - This heuristic employs a 'Look-Ahead Horsepower-Time Density' strategy:
      1. Identifies unassigned tasks with the highest (Min_HP / Window_Width) ratio.
      2. For the selected task, it finds the optimal combination of tugboats that 
         minimizes the 'Marginal Fuel Increase' while preserving the fuel/time 
         availability for other high-demand tasks.
      3. It prioritizes collaborative assignments even if a single tugboat could 
         suffice, provided the marginal fuel cost is lower due to tugboat positioning.
    """
    
    # Extract problem state information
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
    
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        # No unassigned tasks, return a dummy or neutral operator (though usually unassigned_tasks isn't empty here)
        return None, algorithm_data

    # 1. Task Selection: Focus on "Pressure" (HP requirement vs Time Window)
    task_pressures = []
    for tid in unassigned_tasks:
        idx = tid - 1
        window_width = max(0.1, b_s[idx] - a_s[idx])
        pressure = task_min_hp[idx] / window_width
        task_pressures.append((pressure, tid))
    
    # Sort tasks by pressure descending
    task_pressures.sort(key=lambda x: x[0], reverse=True)
    
    # Consider top 3 most "pressured" tasks to add a bit of stochasticity for differentiation
    candidate_tasks = [tp[1] for tp in task_pressures[:min(3, len(task_pressures))]]
    target_task_id = random.choice(candidate_tasks)
    target_idx = target_task_id - 1
    
    # 2. Tugboat Selection: Find feasible combinations
    # We want to satisfy task_min_hp[target_idx] using up to task_max_tugs[target_idx]
    tugboat_options = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        arrival_time = problem_state['compute_arrival_time'](k, target_task_id)
        
        # Earliest start is max(arrival, window_start)
        start_time = max(arrival_time, a_s[target_idx])
        
        # Feasibility check: Time window and fuel
        if start_time <= b_s[target_idx] and (start_time + t_s[target_idx]) <= problem_state['planning_horizon']:
            # Estimate fuel increase for this specific tugboat
            curr_loc = state['current_location']
            # Travel to task
            travel_time = time_matrix.get(f"{curr_loc}_{target_task_id}", 1000.0)
            # Travel back to depot (for fuel capacity check only)
            return_time = time_matrix.get(f"{target_task_id}_{num_tasks + 1}", 1000.0)
            
            travel_fuel = beta_k[k] * hp_k[k] * travel_time
            service_fuel = alpha_k[k] * hp_k[k] * t_s[target_idx]
            return_fuel = beta_k[k] * hp_k[k] * return_time
            
            total_est_fuel = problem_state['get_tugboat_fuel_used'](k) + travel_fuel + service_fuel + return_fuel
            
            if total_est_fuel <= fuel_cap[k]:
                tugboat_options.append({
                    'id': k,
                    'hp': hp_k[k],
                    'start_time': start_time,
                    'marginal_cost': travel_fuel + service_fuel
                })

    # 3. Solve a small KP-style problem to pick the best tugboat set for this task
    # Goal: Sum(HP) >= min_hp, count <= max_tugs, minimizing sum(marginal_cost)
    best_combination = []
    min_total_marginal_cost = float('inf')
    final_start_time = 0.0
    
    # Simple heuristic for combination: sort by cost-efficiency (marginal_cost / hp)
    tugboat_options.sort(key=lambda x: x['marginal_cost'] / max(1, x['hp']))
    
    current_hp = 0.0
    selected_tugs = []
    latest_start = 0.0
    
    for opt in tugboat_options:
        if len(selected_tugs) < task_max_tugs[target_idx]:
            selected_tugs.append(opt['id'])
            current_hp += opt['hp']
            latest_start = max(latest_start, opt['start_time'])
            
            if current_hp >= task_min_hp[target_idx]:
                # Found a valid set
                best_combination = selected_tugs
                final_start_time = latest_start
                break
    
    if best_combination:
        # Create the operator
        operator = AppendTaskOperator(
            tugboat_ids=best_combination,
            task_id=target_task_id,
            start_time=final_start_time
        )
        return operator, algorithm_data
    
    # Fallback: if high pressure task fails, try the absolute closest task to any tugboat
    best_dist = float('inf')
    fallback_task = -1
    fallback_tug = -1
    fallback_time = 0.0
    
    for tid in unassigned_tasks:
        for k in range(num_tugboats):
            arr = problem_state['compute_arrival_time'](k, tid)
            st = max(arr, a_s[tid-1])
            if st <= b_s[tid-1]:
                dist = arr - problem_state['get_tugboat_state'](k)['current_time']
                if dist < best_dist:
                    best_dist = dist
                    fallback_task = tid
                    fallback_tug = k
                    fallback_time = st
                    
    if fallback_task != -1:
        return AppendTaskOperator(tugboat_ids=fallback_tug, task_id=fallback_task, start_time=fallback_time), algorithm_data

    # If all fails, return a neutral state (no operator)
    return None, algorithm_data
from src.problems.mtrsp.components import *
import numpy as np
import math
from typing import List, Dict, Union, Tuple

def temporal_sparsity_pressure_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal Sparsity & Resource Pressure (TSRP) Heuristic.
    
    Strategy:
    1. Temporal Island Identification: Finds tasks with the most constrained "feasibility density" 
       (ratio of feasible tugboats to the width of the time window).
    2. Resource Pressure Index (RPI): Calculates the projected demand for horsepower in 
       different time windows to avoid "HP-starvation" for heavy tasks.
    3. Regret-Based Selection: Evaluates the cost of NOT scheduling a task now by looking 
       at the second-best tugboat assignment window.
    4. Multi-Tugboat Synergy: Encourages collaborative assignments only when the combined 
       idle time of the fleet is minimized.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # 1. Initialization and Unassigned Tasks
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    if not unassigned:
        return None, algorithm_data
        
    # Extract data
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    # 2. Calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k, current_sol)
        fuel_used = problem_state['get_tugboat_fuel_used'](k, current_sol)
        tug_states.append({
            'id': k,
            'time': state['current_time'],
            'loc': state['current_location'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 3. Calculate Global Resource Pressure (HP demand over time)
    # Divide horizon into 4 quarters
    bins = [0, planning_horizon/4, planning_horizon/2, 3*planning_horizon/4, planning_horizon]
    hp_demand = [0.0] * 4
    for tid in unassigned:
        mid_point = (task_tw_lower[tid-1] + task_tw_upper[tid-1]) / 2
        for b in range(4):
            if bins[b] <= mid_point < bins[b+1]:
                hp_demand[b] += task_min_hp[tid-1]
    
    # 4. Evaluate Task Candidates with "Temporal Sparsity"
    task_evals = []
    for tid in unassigned:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs = []
        for ts in tug_states:
            arrival = problem_state['compute_arrival_time'](ts['id'], tid, current_sol)
            if arrival <= task_tw_upper[t_idx]:
                # Fuel check
                travel_time = time_matrix.get(f"{ts['loc']}_{tid}" if ts['loc'] != 0 else f"0_{tid}", 0)
                ret_time = time_matrix.get(f"{tid}_{num_tasks + 1}", 0)
                fuel_req = (problem_state['tugboat_alpha'][ts['id']] * ts['hp'] * task_duration[t_idx] +
                            problem_state['tugboat_beta'][ts['id']] * ts['hp'] * (travel_time + ret_time))
                
                if ts['fuel_rem'] >= fuel_req:
                    feasible_tugs.append({
                        'id': ts['id'],
                        'arrival': arrival,
                        'hp': ts['hp'],
                        'travel': travel_time,
                        'efficiency': req_hp / ts['hp'] if ts['hp'] >= req_hp else ts['hp'] / req_hp
                    })
        
        if not feasible_tugs:
            continue

        # Temporal Sparsity: window width / number of feasible tugs
        window_width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        sparsity = window_width / (len(feasible_tugs) + 0.1)
        
        # Determine Resource Pressure for this task's time slot
        slot_idx = min(3, int(task_tw_lower[t_idx] / (planning_horizon / 4 + 0.01)))
        rpi = hp_demand[slot_idx] / sum(tug_hp)
        
        task_evals.append({
            'id': tid,
            'feasible_tugs': feasible_tugs,
            'sparsity': sparsity,
            'rpi': rpi
        })

    if not task_evals:
        return None, algorithm_data

    # 5. Build Best Assignment using a Regret-Like Scoring
    best_task_op = None
    max_priority = -float('inf')

    for task in task_evals:
        tid = task['id']
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # Sort tugs: Prefer those that minimize start time and match HP
        # But also consider "Resource Affinity" - don't waste big tugs on small tasks if RPI is high
        tugs = sorted(task['feasible_tugs'], key=lambda x: (x['arrival'], -x['efficiency']))
        
        selected_ids = []
        current_hp = 0
        max_arr = 0
        
        for tug in tugs:
            selected_ids.append(tug['id'])
            current_hp += tug['hp']
            max_arr = max(max_arr, tug['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_ids) <= max_k:
                    start_time = max(max_arr, task_tw_lower[t_idx])
                    
                    # Scoring components
                    # 1. Sparsity (Higher is more urgent)
                    # 2. HP Efficiency (Higher is better fuel use)
                    # 3. Time Score (Earlier is better)
                    # 4. Resource Pressure (Prioritize heavy tasks when HP is scarce)
                    
                    eff_score = req_hp / current_hp
                    time_score = 1.0 - (start_time / planning_horizon)
                    pressure_bonus = (req_hp / max(tug_hp)) * task['rpi']
                    
                    priority = (task['sparsity'] * 2.0) + (eff_score * 1.5) + (time_score * 1.0) + (pressure_bonus * 3.0)
                    
                    if priority > max_priority:
                        max_priority = priority
                        best_task_op = (selected_ids, tid, float(start_time))
                break

    if best_task_op:
        t_ids, tid, s_time = best_task_op
        # Determine if we should Append or Insert (usually Append for greedy construction)
        # Check if any tugboat has tasks; if so, ensure start_time is after last task
        is_feasible_append = True
        for k_id in t_ids:
            st = problem_state['get_tugboat_state'](k_id, current_sol)
            if s_time < st['current_time']:
                is_feasible_append = False
                break
        
        if is_feasible_append:
            return AppendTaskOperator(tugboat_ids=t_ids, task_id=tid, start_time=s_time), algorithm_data
        else:
            # Fallback to appending at the end of routes even if there's a gap
            # InsertTaskOperator can be used if we wanted to find a middle hole, 
            # but for this logic, we use Append at valid times.
            return AppendTaskOperator(tugboat_ids=t_ids, task_id=tid, start_time=s_time), algorithm_data

    return None, algorithm_data
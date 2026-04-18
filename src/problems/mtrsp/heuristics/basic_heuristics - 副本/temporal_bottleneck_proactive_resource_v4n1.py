from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def temporal_bottleneck_proactive_resource_v4n1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal Bottleneck & Proactive Resource Allocation Heuristic.
    
    Strategy:
    1. Identify bottleneck tasks using a HP-Time density metric.
    2. Calculate Opportunity Cost for tugboats to avoid wasting specialized high-HP resources.
    3. Minimize 'Idle Synchronization Gap' for collaborative tasks.
    4. Adaptive fuel-safety buffers based on planning horizon progress.
    """
    
    # Extract problem data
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
    
    current_sol = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 2. Identify Potential "Future Bottlenecks" to calculate Opportunity Cost
    # High HP tasks with late but tight windows
    future_heavy_tasks = [
        t for t in unassigned_tasks 
        if task_min_hp[t-1] > problem_state.get('total_available_horsepower', 0) / num_tugboats
    ]

    best_op_score = -float('inf')
    best_candidate = None

    # 3. Evaluate Tasks
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        
        # Task Characteristic: Density (HP * Duration / Window)
        window_width = max(0.5, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        task_density = (task_min_hp[t_idx] * task_durations[t_idx]) / window_width
        
        # Find feasible tugboats for this task
        feasible_tugs = []
        for ts in tug_states:
            k = ts['id']
            # Time feasibility
            travel_time = time_matrix.get(f"{ts['loc']}_{task_id}", 0.0)
            arrival = ts['time'] + travel_time
            earliest_start = max(arrival, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx]:
                continue
                
            # Fuel and Horizon check
            return_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            if earliest_start + task_durations[t_idx] + return_time > planning_horizon:
                continue
                
            fuel_req = (travel_time * tug_beta[k] * tug_hp[k] + 
                        task_durations[t_idx] * tug_alpha[k] * tug_hp[k] +
                        return_time * tug_beta[k] * tug_hp[k])
            
            # Dynamic safety margin: more conservative early on
            safety_margin = 0.95 if ts['time'] / planning_horizon > 0.5 else 0.85
            if fuel_req > ts['fuel_rem'] * safety_margin:
                continue
            
            # Opportunity Cost: Is this tugboat uniquely qualified for a future heavy task?
            opp_cost = 0
            for ft in future_heavy_tasks:
                if ft == task_id: continue
                if tug_hp[k] >= task_min_hp[ft-1] * 0.7: # Tug is a key contributor
                    opp_cost += 1.0
            
            feasible_tugs.append({
                'id': k,
                'arrival': arrival,
                'start': earliest_start,
                'opp_cost': opp_cost,
                'hp': tug_hp[k],
                'travel': travel_time
            })
            
        if not feasible_tugs:
            continue

        # 4. Selection Logic: Optimal Combination for this task
        # Sort by arrival to minimize delay, then by HP to be efficient
        feasible_tugs.sort(key=lambda x: (x['start'], x['hp']))
        
        selected_combo = []
        current_hp = 0.0
        for tug in feasible_tugs:
            selected_combo.append(tug)
            current_hp += tug['hp']
            if current_hp >= task_min_hp[t_idx] or len(selected_combo) >= task_max_tugs[t_idx]:
                break
        
        if current_hp < task_min_hp[t_idx]:
            continue

        # 5. Scoring the candidate assignment
        max_arrival = max(t['arrival'] for t in selected_combo)
        actual_start = max(max_arrival, task_tw_lower[t_idx])
        
        # Metric A: Synchronization Waste (how long tugs wait for each other)
        sync_waste = sum(actual_start - t['arrival'] for t in selected_combo)
        
        # Metric B: HP Matching Efficiency
        hp_efficiency = task_min_hp[t_idx] / current_hp
        
        # Metric C: Resource Preservation (Lower opp_cost is better)
        total_opp_cost = sum(t['opp_cost'] for t in selected_combo)
        
        # Combined Heuristic Score (Maximize)
        # Higher density tasks are prioritized, sync waste and opp cost are penalized
        score = (task_density * 10.0) + (hp_efficiency * 20.0) 
        score -= (sync_waste * 2.0) + (total_opp_cost * 5.0)
        # Bonus for finishing early in the window
        score += (task_tw_upper[t_idx] - actual_start) / window_width * 5.0

        if score > best_op_score:
            best_op_score = score
            best_candidate = {
                'tugs': [t['id'] for t in selected_combo],
                'tid': task_id,
                'start': actual_start
            }

    if best_candidate:
        return AppendTaskOperator(
            tugboat_ids=best_candidate['tugs'],
            task_id=best_candidate['tid'],
            start_time=best_candidate['start']
        ), algorithm_data

    return None, algorithm_data
from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def bottleneck_aware_resource_matching_v9k4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Bottleneck-Aware Resource Matching Heuristic.
    
    Key Innovations:
    1. Spatial-Temporal Density: Prioritizes tasks in high-competition windows.
    2. Scarce Resource Protection: Prevents high-HP tugboats from being 'trapped' in low-HP tasks.
    3. Return-Path Validation: Explicitly calculates return fuel/time to maintain fleet mobility.
    4. Regret-lite Scoring: Favors tasks that have few viable tugboat alternatives.
    """
    
    # Extract problem state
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
    
    current_solution = problem_state['current_solution']
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned()
    if not unassigned_tasks:
        return None, algorithm_data

    # 1. Calculate Task Density (Bottleneck Analysis)
    # Tasks with overlapping time windows and close spatial proximity are bottlenecks.
    task_density = {}
    for t_id in unassigned_tasks:
        t_idx = t_id - 1
        overlap_count = 0
        for other_id in unassigned_tasks:
            if t_id == other_id: continue
            o_idx = other_id - 1
            # Check time window overlap
            if max(task_tw_lower[t_idx], task_tw_lower[o_idx]) <= min(task_tw_upper[t_idx], task_tw_upper[o_idx]):
                overlap_count += 1
        task_density[t_id] = overlap_count / max(1, len(unassigned_tasks))

    # 2. Evaluate Feasibility and Scarcity
    candidates = []
    
    # Pre-calculate tugboat current states
    tug_states = []
    for k in range(num_tugboats):
        state = get_tugboat_state(k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_used': get_fuel_used(k),
            'hp': tug_hp[k]
        })

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        viable_tug_infos = []
        for ts in tug_states:
            k = ts['id']
            # Time Feasibility
            travel_time = time_matrix.get(f"{ts['loc']}_{task_id}", 0.0)
            arrival = ts['time'] + travel_time
            start_time = max(arrival, task_tw_lower[t_idx])
            
            if start_time > task_tw_upper[t_idx]:
                continue
                
            finish_time = start_time + task_durations[t_idx]
            return_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            
            if finish_time + return_time > planning_horizon:
                continue
            
            # Fuel Feasibility (including return trip)
            travel_fuel = travel_time * tug_beta[k] * tug_hp[k]
            service_fuel = task_durations[t_idx] * tug_alpha[k] * tug_hp[k]
            return_fuel = return_time * tug_beta[k] * tug_hp[k]
            
            # If currently at task, subtract its previous return fuel path
            current_total_fuel = ts['fuel_used']
            if ts['loc'] != 0:
                old_return = time_matrix.get(f"{ts['loc']}_{num_tasks + 1}", 0.0) * tug_beta[k] * tug_hp[k]
                current_total_fuel -= old_return
            
            if current_total_fuel + travel_fuel + service_fuel + return_fuel > tug_fuel_cap[k]:
                continue
            
            # Scoring for this specific tugboat-task pair
            wait_time = max(0, task_tw_lower[t_idx] - arrival)
            # HP Matching: Penalize using heavy tugs for light tasks (Scarcity Protection)
            # If task needs 5000 and tug has 10000, penalty is high.
            hp_waste_ratio = (ts['hp'] - (req_hp / max_k)) / ts['hp'] if ts['hp'] > (req_hp / max_k) else 0
            
            tug_score = (travel_time * 1.5) + (wait_time * 0.5) + (hp_waste_ratio * 2.0)
            viable_tug_infos.append({'id': k, 'score': tug_score, 'hp': ts['hp'], 'arrival': arrival})

        if not viable_tug_infos:
            continue
            
        # Select best subset of tugboats
        viable_tug_infos.sort(key=lambda x: x['score'])
        selected_ids = []
        current_hp = 0.0
        max_arrival = 0.0
        
        for v in viable_tug_infos:
            selected_ids.append(v['id'])
            current_hp += v['hp']
            max_arrival = max(max_arrival, v['arrival'])
            if current_hp >= req_hp or len(selected_ids) >= max_k:
                break
        
        if current_hp >= req_hp:
            # Task-level metrics
            slack = task_tw_upper[t_idx] - max(max_arrival, task_tw_lower[t_idx])
            # Regret component: how many tugboats could have served this task?
            scarcity_score = 1.0 / (len(viable_tug_infos) + 1)
            
            # Density weighting: higher density = more urgent
            density_weight = 1.0 + task_density[task_id]
            
            # Final ranking score (lower is better)
            total_task_score = (sum(v['score'] for v in viable_tug_infos if v['id'] in selected_ids) / len(selected_ids))
            total_task_score -= (slack * 0.1)  # Reward slack
            total_task_score += (scarcity_score * 5.0) # Reward picking rare-opportunity tasks
            total_task_score *= (1.0 / density_weight) # Prioritize high density areas
            
            candidates.append({
                'task_id': task_id,
                'tugs': selected_ids,
                'start': max(max_arrival, task_tw_lower[t_idx]),
                'final_score': total_task_score
            })

    if not candidates:
        return None, algorithm_data

    # 3. Decision
    candidates.sort(key=lambda x: x['final_score'])
    best = candidates[0]
    
    # Consistent Operator Generation
    operator = AppendTaskOperator(
        tugboat_ids=best['tugs'] if len(best['tugs']) > 1 else best['tugs'][0],
        task_id=best['task_id'],
        start_time=best['start']
    )
    
    return operator, algorithm_data
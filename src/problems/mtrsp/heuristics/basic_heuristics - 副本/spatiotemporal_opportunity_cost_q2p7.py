from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatiotemporal_opportunity_cost_q2p7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Spatio-Temporal Opportunity Cost (STOC) Heuristic.
    
    Strategy:
    1. Identifies tasks with high 'Regret' (Opportunity Cost) to prioritize scheduling.
    2. Implements a Shadow Price for Tugboat Horsepower to prevent 'overkill' assignments.
    3. Evaluates Temporal Slack to ensure planning horizon is utilized efficiently.
    """
    
    # 1. Initialization and Data Extraction
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    current_sol = problem_state['current_solution']
    time_matrix = problem_state['time_matrix']
    
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data
        
    # Instance Statistics for normalization
    avg_tw_width = problem_state.get('avg_time_window_width', 2.0)
    max_travel = problem_state.get('max_travel_time', 1.0)
    hp_coverage = problem_state.get('horsepower_coverage', 1.0)
    
    # 2. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'time': state['current_time'],
            'loc': state['current_location'],
            'hp': problem_state['tugboat_horsepower'][k],
            'fuel_rem': problem_state['tugboat_fuel_capacity'][k] - fuel_used,
            'alpha': problem_state['tugboat_alpha'][k],
            'beta': problem_state['tugboat_beta'][k]
        })

    # 3. Evaluate Task-Tugboat Candidates
    task_candidates = []
    
    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = problem_state['task_min_horsepower'][t_idx]
        max_t = problem_state['task_max_tugs'][t_idx]
        duration = problem_state['task_service_time'][t_idx]
        tw_low = problem_state['task_time_window_lower'][t_idx]
        tw_high = problem_state['task_time_window_upper'][t_idx]
        
        viable_tugs_for_task = []
        
        for tug in tug_states:
            # Time feasibility
            travel_time = time_matrix.get(f"{tug['loc']}_{task_id}", 0.0)
            arrival = tug['time'] + travel_time
            start_time = max(arrival, tw_low)
            
            if start_time > tw_high:
                continue
            
            finish_time = start_time + duration
            return_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            
            if finish_time + return_time > problem_state['planning_horizon']:
                continue
                
            # Fuel feasibility
            travel_fuel = travel_time * tug['beta'] * tug['hp']
            service_fuel = duration * tug['alpha'] * tug['hp']
            # Simplified return fuel check
            total_needed = travel_fuel + service_fuel + (return_time * tug['beta'] * tug['hp'])
            
            if total_needed > tug['fuel_rem']:
                continue
            
            # Cost Scoring (Spatio-Temporal + HP Shadow Price)
            # HP Shadow Price: Penalize using high-HP tugs for low-HP tasks if HP is scarce
            hp_waste = tug['hp'] - req_hp
            hp_penalty = (hp_waste / req_hp) * (1.5 if hp_coverage < 1.2 else 0.5)
            
            spatial_cost = travel_time / max_travel
            temporal_cost = (start_time - tw_low) / avg_tw_width
            
            score = spatial_cost + temporal_cost + max(0, hp_penalty)
            
            viable_tugs_for_task.append({
                'id': tug['id'],
                'score': score,
                'start_time': start_time,
                'hp': tug['hp']
            })
            
        if not viable_tugs_for_task:
            continue
            
        # Determine best combination for this task
        viable_tugs_for_task.sort(key=lambda x: x['score'])
        
        selected_ids = []
        current_hp = 0.0
        max_start = 0.0
        combined_score = 0.0
        
        for vt in viable_tugs_for_task:
            selected_ids.append(vt['id'])
            current_hp += vt['hp']
            max_start = max(max_start, vt['start_time'])
            combined_score += vt['score']
            if current_hp >= req_hp or len(selected_ids) >= max_t:
                break
        
        if current_hp >= req_hp:
            # Calculate Regret (Difference to second-best single or partial combo)
            # If only one combo is possible, regret is high
            regret = 10.0
            if len(viable_tugs_for_task) > len(selected_ids):
                next_score = viable_tugs_for_task[len(selected_ids)]['score']
                regret = next_score - (combined_score / len(selected_ids))
            
            # Urgency factor (Time window pressure)
            urgency = 1.0 - ((tw_high - max_start) / (tw_high - tw_low + 0.001))
            
            task_candidates.append({
                'task_id': task_id,
                'tugboat_ids': selected_ids,
                'start_time': max_start,
                'priority': regret + (2.0 * urgency) - (0.5 * (combined_score / len(selected_ids)))
            })

    # 4. Select and Execute
    if not task_candidates:
        return None, algorithm_data
        
    # Sort by priority (higher is better)
    task_candidates.sort(key=lambda x: x['priority'], reverse=True)
    best = task_candidates[0]
    
    # Check if we should append or insert (usually append for greedy construction)
    # Using AppendTaskOperator as the primary mutation for this logic
    operator = AppendTaskOperator(
        tugboat_ids=best['tugboat_ids'] if len(best['tugboat_ids']) > 1 else best['tugboat_ids'][0],
        task_id=best['task_id'],
        start_time=best['start_time']
    )
    
    return operator, algorithm_data
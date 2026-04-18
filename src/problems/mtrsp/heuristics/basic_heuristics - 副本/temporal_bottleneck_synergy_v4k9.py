from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def temporal_bottleneck_synergy_v4k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Temporal Bottleneck Synergy Heuristic.
    
    This heuristic identifies 'bottleneck' tasks that have the highest impact on 
    fleet-wide reachability and prioritizes them using a synchronized cost function.
    """
    
    # 1. State Extraction
    current_solution = problem_state['current_solution']
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data
    
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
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
    hp_variability = problem_state.get('horsepower_variability', 0.0)
    
    # 2. Pre-calculate Tugboat States
    tug_states = []
    for k in range(num_tugs):
        state = problem_state['get_tugboat_state'](k)
        fuel_used = problem_state['get_tugboat_fuel_used'](k)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_rem': tug_fuel_cap[k] - fuel_used,
            'hp': tug_hp[k]
        })

    # 3. Evaluate Tasks based on Reachability and Opportunity Cost
    best_task_op = None
    max_priority_score = -float('inf')

    for task_id in unassigned_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_k = task_max_tugs[t_idx]
        
        # Calculate Reachability Score (How many tugs can actually reach this task?)
        feasible_tugs = []
        for tug in tug_states:
            travel_key = f"{tug['loc']}_{task_id}"
            travel_time = time_matrix.get(travel_key, 0.0)
            arrival = tug['time'] + travel_time
            
            # Constraints Check
            if arrival > task_tw_upper[t_idx]:
                continue
            
            # Fuel Check (including return trip)
            return_time = time_matrix.get(f"{task_id}_{num_tasks + 1}", 0.0)
            service_fuel = task_durations[t_idx] * tug_alpha[tug['id']] * tug['hp']
            travel_fuel = (travel_time + return_time) * tug_beta[tug['id']] * tug['hp']
            
            if service_fuel + travel_fuel > tug['fuel_rem'] * 0.98:
                continue
                
            # Calculate Tugboat-Task Match Score
            wait_time = max(0, task_tw_lower[t_idx] - arrival)
            # HP Matching: prefer smaller HP if it fits, but keep a buffer if variability is high
            hp_efficiency = req_hp / tug['hp'] if tug['hp'] >= (req_hp * 0.8) else 0
            
            tug_match_score = (1.0 / (travel_time + wait_time + 0.5)) * (hp_efficiency ** 1.5)
            feasible_tugs.append({
                'id': tug['id'],
                'arrival': arrival,
                'score': tug_match_score,
                'hp': tug['hp']
            })
            
        if not feasible_tugs:
            continue
            
        # Select best subset of tugboats for this task
        feasible_tugs.sort(key=lambda x: x['score'], reverse=True)
        
        selected_ids = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        # Greedy selection to meet HP
        for tug_info in feasible_tugs:
            selected_ids.append(tug_info['id'])
            current_hp += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            if current_hp >= req_hp:
                break
        
        if current_hp < req_hp or len(selected_ids) > max_k:
            continue
            
        # 4. Global Priority Calculation
        # Urgency: Width of window
        tw_width = max(0.5, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        urgency = 1.0 / math.log(tw_width + 1.1)
        
        # Synchronization Gap: Penalty if tugboats arrive at very different times
        sync_gap = sum(abs(latest_arrival - next(t['arrival'] for t in feasible_tugs if t['id'] == tid)) for tid in selected_ids)
        
        # Reachability Loss: How many other tasks are reachable by these tugs?
        # A high loss means these tugs are critical for other tasks too.
        reachability_loss = 0
        for other_task in unassigned_tasks:
            if other_task == task_id: continue
            for tid in selected_ids:
                # Simple check: can tug reach other task's window?
                if time_matrix.get(f"0_{other_task}", 0) < task_tw_upper[other_task-1]:
                    reachability_loss += 1

        # Final score synthesis
        start_time = max(latest_arrival, task_tw_lower[t_idx])
        
        # Components: +Urgency, +HP_Efficiency, -SyncGap, -TravelTime
        avg_travel = sum(time_matrix.get(f"{tug_states[tid]['loc']}_{task_id}", 0) for tid in selected_ids) / len(selected_ids)
        
        priority_score = (urgency * 40.0) + \
                         (reachability_loss * 2.0) + \
                         ((req_hp / current_hp) * 25.0) - \
                         (sync_gap * 5.0) - \
                         (avg_travel * 10.0)

        if priority_score > max_priority_score:
            max_priority_score = priority_score
            best_task_op = (selected_ids, task_id, start_time)

    # 5. Return Operator
    if best_task_op:
        t_ids, task_id, start_t = best_task_op
        # Check if we should use Append or Insert (standardizing on Append for greedy construction)
        # But logically ensuring it follows the last task in the route
        return AppendTaskOperator(tugboat_ids=t_ids, task_id=task_id, start_time=start_t), algorithm_data

    return None, algorithm_data
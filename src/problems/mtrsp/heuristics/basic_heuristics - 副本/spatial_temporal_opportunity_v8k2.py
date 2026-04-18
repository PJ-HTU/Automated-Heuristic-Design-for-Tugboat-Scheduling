from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def spatial_temporal_opportunity_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Spatial-Temporal Opportunity Cost Heuristic.
    
    This heuristic focuses on minimizing the 'dead-head' (empty travel) time and 
    maximizing the 'temporal density' of the schedule. It ranks tasks by an 
    opportunity cost metric that considers how much of a tugboat's remaining 
    capacity (time and fuel) is consumed relative to the task's requirements.
    """
    
    # 1. Extract Problem Parameters
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state.get('planning_horizon', 24.0)
    
    # 2. Get Current State
    current_sol = problem_state['current_solution']
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned = get_unassigned_tasks(current_sol)
    if not unassigned:
        return None, algorithm_data

    # 3. Analyze Tugboat Availability
    tug_states = []
    for k in range(num_tugs):
        state = get_tugboat_state(k, current_sol)
        fuel_consumed = get_tugboat_fuel_used(k, current_sol)
        tug_states.append({
            'id': k,
            'loc': state['current_location'],
            'time': state['current_time'],
            'fuel_left': tug_fuel_cap[k] - fuel_consumed,
            'hp': tug_hp[k]
        })

    # 4. Score Tasks based on Spatial-Temporal Opportunity Cost
    task_scores = []
    for tid in unassigned:
        t_idx = tid - 1
        
        # Find feasible tugboats and calculate their "cost" to reach this task
        feasible_tugs_for_task = []
        for tug in tug_states:
            # Travel time to task
            loc_key = f"{tug['loc']}_{tid}" if tug['loc'] != 0 else f"0_{tid}"
            travel_to = time_matrix.get(loc_key, 0.0)
            
            # Return to depot check
            return_key = f"{tid}_{num_tasks + 1}"
            travel_back = time_matrix.get(return_key, 0.0)
            
            arr_time = tug['time'] + travel_to
            start_time = max(arr_time, task_tw_lower[t_idx])
            
            # Basic Feasibility (Time & Fuel)
            if start_time <= task_tw_upper[t_idx] and (start_time + task_duration[t_idx] + travel_back) <= horizon:
                service_fuel = problem_state['tugboat_alpha'][tug['id']] * tug['hp'] * task_duration[t_idx]
                transit_fuel = problem_state['tugboat_beta'][tug['id']] * tug['hp'] * (travel_to + travel_back)
                
                if (service_fuel + transit_fuel) <= tug['fuel_left']:
                    # Metric: Idle time + Travel time (Spatial-Temporal waste)
                    waste = (start_time - tug['time']) 
                    feasible_tugs_for_task.append({
                        'id': tug['id'],
                        'start': start_time,
                        'waste': waste,
                        'hp': tug['hp']
                    })
        
        if not feasible_tugs_for_task:
            continue
            
        # Sort tugboats for this task by minimum waste (Spatial-Temporal Proximity)
        feasible_tugs_for_task.sort(key=lambda x: x['waste'])
        
        # Calculate if task can be completed and its "Opportunity Cost"
        needed_hp = task_min_hp[t_idx]
        selected_tugs = []
        accumulated_hp = 0
        max_start = 0
        total_waste = 0
        
        for ft in feasible_tugs_for_task:
            selected_tugs.append(ft['id'])
            accumulated_hp += ft['hp']
            max_start = max(max_start, ft['start'])
            total_waste += ft['waste']
            
            if accumulated_hp >= needed_hp:
                if len(selected_tugs) <= task_max_tugs[t_idx]:
                    # Priority Score logic:
                    # 1. Lower total waste (spatial-temporal proximity)
                    # 2. Higher urgency (early deadline)
                    # 3. HP efficiency (don't waste huge tugs on tiny tasks)
                    urgency = 1.0 / (task_tw_upper[t_idx] - max_start + 0.1)
                    hp_efficiency = needed_hp / accumulated_hp
                    
                    # We want to minimize this score
                    score = total_waste * (1.0 / (urgency + 0.001)) * (1.0 / (hp_efficiency + 0.001))
                    
                    task_scores.append({
                        'tid': tid,
                        'tugs': selected_tugs,
                        'start': max_start,
                        'score': score
                    })
                break
    
    # 5. Execute Best Operator
    if not task_scores:
        return None, algorithm_data
        
    # Pick task with the lowest opportunity cost score
    task_scores.sort(key=lambda x: x['score'])
    best_match = task_scores[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_match['tugs'],
        task_id=best_match['tid'],
        start_time=best_match['start']
    ), algorithm_data
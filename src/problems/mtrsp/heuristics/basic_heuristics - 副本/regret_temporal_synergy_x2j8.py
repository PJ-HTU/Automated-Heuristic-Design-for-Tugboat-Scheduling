from src.problems.mtrsp.components import *
import math
import numpy as np
from typing import List, Dict, Union, Tuple

def regret_temporal_synergy_x2j8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Regret-Based Temporal Synergy (RBTS) Heuristic.
    
    Strategy:
    1. Regret Analysis: Identifies tasks that will become significantly harder to schedule 
       if not picked immediately.
    2. Minimal Surplus HP: Selects tugboat combinations that satisfy HP requirements 
       with minimal 'overkill', preserving high-capacity tugboats for demanding tasks.
    3. Temporal Continuity: Prioritizes assignments that minimize the gap between 
       tugboat availability and task start time.
    """
    
    # 1. Extraction and Helper Initialization
    current_sol = problem_state['current_solution']
    unassigned = problem_state['get_unassigned_tasks'](current_sol)
    if not unassigned:
        return None, algorithm_data

    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    get_tugboat_state = problem_state['get_tugboat_state']
    get_fuel_used = problem_state['get_tugboat_fuel_used']
    
    # 2. Evaluate all unassigned tasks for "Best" and "Second Best" assignments
    task_evaluation = []
    
    for tid in unassigned:
        t_idx = tid - 1
        req_hp = task_min_hp[t_idx]
        max_t = task_max_tugs[t_idx]
        
        # Find all feasible tugboats for this task
        feasible_tugs = []
        for kid in range(num_tugboats):
            state = get_tugboat_state(kid, current_sol)
            curr_loc = state['current_location']
            curr_time = state['current_time']
            
            loc_key = f"{curr_loc}_{tid}" if curr_loc != 0 else f"0_{tid}"
            travel_time = time_matrix.get(loc_key, 0)
            arrival = curr_time + travel_time
            start_time = max(arrival, task_tw_lower[t_idx])
            
            # Basic Feasibility
            if start_time <= task_tw_upper[t_idx] and (start_time + task_duration[t_idx]) <= planning_horizon:
                # Fuel check
                ret_key = f"{tid}_{num_tasks + 1}"
                return_travel = time_matrix.get(ret_key, 0)
                fuel_needed = (problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[t_idx] +
                               problem_state['tugboat_beta'][kid] * tug_hp[kid] * (travel_time + return_travel))
                
                if get_fuel_used(kid, current_sol) + fuel_needed <= tug_fuel_cap[kid]:
                    feasible_tugs.append({
                        'id': kid,
                        'hp': tug_hp[kid],
                        'start': start_time,
                        'waste': 0 # Placeholder
                    })
        
        if not feasible_tugs:
            continue
            
        # Try to find the best tugboat combinations for this task
        # To handle combinations efficiently, we sort by start time then by HP efficiency
        feasible_tugs.sort(key=lambda x: (x['start'], x['hp']))
        
        combinations = []
        # Greedy search for valid combinations
        for start_idx in range(len(feasible_tugs)):
            group = []
            group_hp = 0
            latest_start = 0
            
            # Small optimization: only look at a window of tugs
            for j in range(start_idx, min(start_idx + max_t, len(feasible_tugs))):
                group.append(feasible_tugs[j])
                group_hp += feasible_tugs[j]['hp']
                latest_start = max(latest_start, feasible_tugs[j]['start'])
                
                if group_hp >= req_hp:
                    if latest_start <= task_tw_upper[t_idx]:
                        hp_surplus = group_hp - req_hp
                        # Score: Time (primary) + HP Waste (secondary)
                        score = latest_start + (hp_surplus / 5000.0)
                        combinations.append({
                            'tugs': [t['id'] for t in group],
                            'start': latest_start,
                            'score': score
                        })
                    break
        
        if combinations:
            combinations.sort(key=lambda x: x['score'])
            best_score = combinations[0]['score']
            # Regret is the difference to the 2nd best combination (if exists)
            regret = combinations[1]['score'] - best_score if len(combinations) > 1 else 5.0
            
            task_evaluation.append({
                'tid': tid,
                'best_op': combinations[0],
                'regret': regret
            })

    if not task_evaluation:
        return None, algorithm_data

    # 3. Decision: Pick the task with the highest regret
    # If regrets are tied, pick the one with the earliest start time
    task_evaluation.sort(key=lambda x: (-x['regret'], x['best_op']['start']))
    
    best_choice = task_evaluation[0]
    
    return AppendTaskOperator(
        tugboat_ids=best_choice['best_op']['tugs'],
        task_id=best_choice['tid'],
        start_time=float(best_choice['best_op']['start'])
    ), algorithm_data
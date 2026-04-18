from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple

def synergy_collaborative_scheduler_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A specialized heuristic designed for instances with low differentiation.
    Focuses on 'Synergy-based Task Assignment':
    1. Identifies the most constrained unassigned task based on time window and HP requirements.
    2. Finds a synergistic group of tugboats that can meet the HP requirement with minimum 
       combined arrival time variance and fuel waste.
    """
    # 1. Extract necessary data
    unassigned_tasks = problem_state['get_unassigned_tasks']()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tugboat_hp = problem_state['tugboat_horsepower']
    
    # 2. Select the "Critical Task"
    # Criteria: Earliest deadline (upper bound) and high HP requirement
    critical_task = None
    min_slack = float('inf')
    
    for tid in unassigned_tasks:
        idx = tid - 1
        # Slack is a combination of time window tightness and HP difficulty
        slack = task_tw_upper[idx] - (task_min_hp[idx] / sum(tugboat_hp))
        if slack < min_slack:
            min_slack = slack
            critical_task = tid
            
    if critical_task is None:
        return None, algorithm_data

    # 3. Find the Best Synergistic Tugboat Group for the Critical Task
    task_idx = critical_task - 1
    req_hp = task_min_hp[task_idx]
    max_tugs = task_max_tugs[task_idx]
    
    # Calculate availability for all tugboats
    tug_stats = []
    for k in range(num_tugboats):
        state = problem_state['get_tugboat_state'](k)
        arrival_time = problem_state['compute_arrival_time'](k, critical_task)
        # Earliest possible start is max(arrival, time window lower)
        earliest_start = max(arrival_time, task_tw_lower[task_idx])
        
        # Tugboat is only a candidate if it can arrive before the window closes
        if earliest_start <= task_tw_upper[task_idx]:
            tug_stats.append({
                'id': k,
                'hp': tugboat_hp[k],
                'ready_time': earliest_start,
                'fuel_efficiency': problem_state['tugboat_beta'][k] # Travel fuel rate
            })
            
    # Sort tugboats by ready time to minimize waiting
    tug_stats.sort(key=lambda x: x['ready_time'])
    
    # Simple greedy search for the best subset
    best_group = []
    best_start_time = 0
    
    # Try to find the smallest group of tugboats that are ready earliest
    current_hp = 0
    candidates = []
    for tug in tug_stats:
        candidates.append(tug)
        current_hp += tug['hp']
        
        if current_hp >= req_hp:
            if len(candidates) <= max_tugs:
                best_group = [t['id'] for t in candidates]
                best_start_time = max(t['ready_time'] for t in candidates)
                break
            else:
                # If we exceed max_tugs, remove the least HP-efficient (lowest HP)
                candidates.sort(key=lambda x: x['hp'])
                while len(candidates) > max_tugs or (current_hp - candidates[0]['hp'] >= req_hp):
                    removed = candidates.pop(0)
                    current_hp -= removed['hp']
                    if len(candidates) <= max_tugs and current_hp >= req_hp:
                        best_group = [t['id'] for t in candidates]
                        best_start_time = max(t['ready_time'] for t in candidates)
                        break
                if best_group: break

    # 4. Return Operator
    if best_group:
        # Check if the chosen start time is valid
        if best_start_time <= task_tw_upper[task_idx]:
            # Use AppendTaskOperator as it's safer for building routes in these instances
            operator = AppendTaskOperator(
                tugboat_ids=best_group,
                task_id=critical_task,
                start_time=best_start_time
            )
            
            # Update algorithm_data with some tracking info
            algorithm_data['last_task_scheduled'] = critical_task
            algorithm_data['synergy_count'] = algorithm_data.get('synergy_count', 0) + 1
            
            return operator, algorithm_data

    # fallback: if no group found for critical task, try the absolute simplest greedy append
    for tid in unassigned_tasks:
        idx = tid - 1
        for k in range(num_tugboats):
            if tugboat_hp[k] >= task_min_hp[idx]:
                arr = problem_state['compute_arrival_time'](k, tid)
                st = max(arr, task_tw_lower[idx])
                if st <= task_tw_upper[idx]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=tid, start_time=st), algorithm_data

    return None, algorithm_data
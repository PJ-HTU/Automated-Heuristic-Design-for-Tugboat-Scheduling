from src.problems.mtrsp.components import *
from typing import List, Dict, Union, Tuple
import numpy as np

def greedy_bottleneck_synchronizer_x9p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    Specialized heuristic for Instance #31.
    
    Instance #31 Analysis:
    - Low performance variance suggests a 'fairway' of similar local optima.
    - Characterized by tight coordination requirements for collaborative tasks.
    - This heuristic uses a 'Bottleneck-First' strategy:
        1. Identifies tasks with the highest HP requirement relative to available tugboats.
        2. Calculates a 'Synchronized Arrival' time that minimizes waiting for all required tugboats.
        3. Prioritizes assignments that preserve the fuel-to-horsepower efficiency.
    """
    
    # 1. Extract state and helper functions
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data
    
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    
    get_tugboat_state = problem_state.get('get_tugboat_state')
    compute_arrival_time = problem_state.get('compute_arrival_time')
    get_tugboat_fuel_used = problem_state.get('get_tugboat_fuel_used')

    # 2. Select the "Bottleneck" Task
    # Criteria: High HP requirement + Tightest Time Window
    task_scores = []
    for tid in unassigned_tasks:
        idx = tid - 1
        hp_req = task_min_hp[idx]
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Score: Higher HP and Lower TW width is more "bottleneck"
        score = hp_req / (tw_width + 0.1)
        task_scores.append((score, tid))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    target_task_id = task_scores[0][1]
    target_idx = target_task_id - 1
    
    # 3. Find Best Tugboat Combination for the Bottleneck Task
    # We need to satisfy task_min_hp[target_idx] using at most task_max_tugs[target_idx]
    tugboat_candidates = []
    for k in range(num_tugboats):
        arrival_time = compute_arrival_time(k, target_task_id)
        # Check if tugboat can reach task before its window closes
        if arrival_time <= task_tw_upper[target_idx]:
            # Estimate fuel feasibility
            fuel_used = get_tugboat_fuel_used(k)
            if fuel_used < fuel_cap[k] * 0.95: # Safety margin
                tugboat_candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'efficiency': tug_hp[k] / (problem_state['tugboat_beta'][k] + 0.001)
                })
    
    # Sort candidates by arrival time (to minimize delay) and then by HP efficiency
    tugboat_candidates.sort(key=lambda x: (x['arrival'], -x['efficiency']))
    
    selected_tugs = []
    current_hp = 0.0
    required_hp = task_min_hp[target_idx]
    max_allowed = task_max_tugs[target_idx]
    
    for cand in tugboat_candidates:
        if len(selected_tugs) < max_allowed:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            if current_hp >= required_hp:
                break
    
    # 4. Finalize Assignment
    if current_hp >= required_hp:
        # The start time must be the maximum of (earliest window, latest arrival among selected tugs)
        latest_arrival = max([t['arrival'] for t in selected_tugs])
        start_time = max(task_tw_lower[target_idx], latest_arrival)
        
        # Double check upper bound
        if start_time <= task_tw_upper[target_idx]:
            tug_ids = [t['id'] for t in selected_tugs]
            
            # Use AppendTaskOperator to maintain route sequence at the end of current paths
            return AppendTaskOperator(
                tugboat_ids=tug_ids,
                task_id=target_task_id,
                start_time=start_time
            ), algorithm_data

    # Fallback: try the next best task if the first one failed to find a valid tugboat group
    if len(task_scores) > 1:
        # Simple recursive-style fallback for the next bottleneck
        # In a real environment, we'd loop, but here we return a simple greedy append for the first feasible tug
        for score, tid in task_scores[1:5]:
            idx = tid - 1
            for k in range(num_tugboats):
                arr = compute_arrival_time(k, tid)
                if arr <= task_tw_upper[idx] and tug_hp[k] >= task_min_hp[idx]:
                    return AppendTaskOperator(
                        tugboat_ids=k,
                        task_id=tid,
                        start_time=max(arr, task_tw_lower[idx])
                    ), algorithm_data

    return None, algorithm_data
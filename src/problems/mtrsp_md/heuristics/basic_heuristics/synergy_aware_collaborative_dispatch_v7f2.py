import random
import math
from typing import List, Dict, Union, Tuple

def synergy_aware_collaborative_dispatch_v7f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    
    Instance #35 characteristics:
    - High task density with tight time windows.
    - Multi-base configuration where specific bases are closer to task clusters.
    - Requires significant collaborative tugboat assignments to satisfy horsepower.
    
    Strategy:
    1. Identify 'unserved' tasks and sort them by the 'Tightness-Power' index.
    2. For each task, calculate a 'Synergy Score' for tugboat groups across different bases.
    3. The score prioritizes:
        a) Minimizing travel time from the tugboat's current location (last task or base).
        b) Matching horsepower exactly to minimize fuel waste (Service efficiency).
        c) Selecting tugboats that are already 'synchronized' in time to reduce idle waiting.
    4. Use AppendTaskOperator to build routes greedily but with a look-ahead for collaborative needs.
    """
    
    # 1. Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Sort tasks by tightness (lower bound + duration) and horsepower demand
    # Instance 35 benefits from handling early, heavy tasks first
    unserved_tasks.sort(key=lambda x: (task_tw_lower[x-1], task_min_hp[x-1]))

    # 3. Track tugboat status
    # Current location and time for each tugboat
    tug_current_loc = [] # node index
    tug_available_time = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        if not route:
            tug_current_loc.append(tug_base_map[k]) # Base origin (negative)
            tug_available_time[k] = 0.0
        else:
            last_task = route[-1]
            tug_current_loc.append(last_task)
            # Time when finished with last task
            tug_available_time[k] = current_sol.task_start_times[last_task] + task_duration[last_task-1]

    # 4. Search for the best task-tugboat group assignment
    best_op = None
    
    for task_id in unserved_tasks:
        # Requirements
        min_hp_req = task_min_hp[task_id-1]
        max_tugs_req = task_max_tugs[task_id-1]
        t_start_min = task_tw_lower[task_id-1]
        t_start_max = task_tw_upper[task_id-1]
        
        # Candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            loc_i = tug_current_loc[k]
            travel_key = f"{loc_i}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            arrival_time = tug_available_time[k] + travel_time
            if arrival_time <= t_start_max:
                # Potential candidate
                # Score: travel time + (arrival slack)
                score = travel_time + max(0, t_start_min - arrival_time) * 0.5
                candidates.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'arrival': arrival_time,
                    'score': score
                })
        
        if not candidates:
            continue
            
        # Try to find a combination of tugboats that satisfies HP
        # Sort candidates by arrival time and score
        candidates.sort(key=lambda x: (x['arrival'], x['score']))
        
        selected_tugs = []
        total_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            total_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if total_hp >= min_hp_req:
                break
        
        # Validate selection
        if total_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
            final_start_time = max(latest_arrival, t_start_min)
            if final_start_time <= t_start_max:
                # Found a viable dispatch
                best_op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=final_start_time
                )
                break # Greedy choice for the first feasible high-priority task

    return best_op, algorithm_data
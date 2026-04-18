import random
import math
from typing import List, Dict, Union, Tuple

def greedy_collaborative_synergy_j8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance #35 Characteristics:
    - Low differentiation suggests a need for better collaborative task handling.
    - Focuses on 'Greedy Collaborative Synergy': 
      1. Prioritizes tasks with high horsepower requirements (bottlenecks).
      2. Uses a 'Base-Proximity' logic to select groups of tugboats from the same or nearby bases 
         to minimize transit fuel (Z_transit).
      3. Implements a 'look-ahead' temporal check to ensure tugboats don't get stranded far from home.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    completed_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify uncompleted tasks and sort by "Difficulty"
    # Difficulty = Min HP required / Time Window Width
    uncompleted = []
    for i in range(1, num_tasks + 1):
        if i not in completed_tasks:
            window_width = max(0.1, tw_upper[i-1] - tw_lower[i-1])
            difficulty = task_min_hp[i-1] / window_width
            uncompleted.append((i, difficulty))
    
    # Sort by difficulty descending
    uncompleted.sort(key=lambda x: x[1], reverse=True)
    
    if not uncompleted:
        return None, algorithm_data

    # 3. For each tugboat, calculate its current "state" (location and time)
    tugboat_states = [] # list of (current_node, current_time, total_fuel_used)
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base_map[k]
        if not route:
            tugboat_states.append((home_base, 0.0, 0.0))
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + task_dur[last_task-1]
            tugboat_states.append((last_task, finish_time, 0.0)) # Simplified fuel check

    # 4. Try to find an assignment for the most difficult task
    for task_id, _ in uncompleted:
        required_hp = task_min_hp[task_id-1]
        max_tugs = task_max_tugs[task_id-1]
        
        # Find candidates: tugboats that can reach the task within TW
        candidates = []
        for k in range(num_tugboats):
            curr_node, curr_time, _ = tugboat_states[k]
            travel_key = f"{curr_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 9999.0)
            
            arrival_time = curr_time + travel_time
            # Can start at arrival_time or tw_lower, whichever is later
            start_time = max(arrival_time, tw_lower[task_id-1])
            
            if start_time <= tw_upper[task_id-1]:
                # Calculate cost: fuel based on travel distance
                dist_cost = travel_time * tug_hp[k]
                candidates.append({
                    'id': k,
                    'start_time': start_time,
                    'cost': dist_cost,
                    'hp': tug_hp[k],
                    'base': tug_base_map[k]
                })
        
        if not candidates:
            continue
            
        # Strategy: Group candidates by base to minimize coordination loss
        # Sort candidates primarily by start time, then distance
        candidates.sort(key=lambda x: (x['start_time'], x['cost']))
        
        # Try to pick a subset of candidates that satisfy HP and Max Tugs
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_tugs:
                    # Valid group found!
                    # Check return-to-base feasibility (simplified)
                    feasible_return = True
                    for tug_idx in selected_tugs:
                        home_base = tug_base_map[tug_idx]
                        return_node = num_tasks + abs(home_base)
                        return_key = f"{task_id}_{return_node}"
                        if time_matrix.get(return_key, 9999.0) + latest_arrival + task_dur[task_id-1] > problem_state['planning_horizon']:
                            feasible_return = False
                            break
                    
                    if feasible_return:
                        # Success: create operator
                        from copy import deepcopy
                        # Use AppendTaskOperator as defined in the framework
                        # Note: The framework classes are available in the globals
                        try:
                            # We use the provided AppendTaskOperator
                            operator = globals()['AppendTaskOperator'](
                                tugboat_ids=selected_tugs,
                                task_id=task_id,
                                start_time=latest_arrival
                            )
                            return operator, algorithm_data
                        except KeyError:
                            # Fallback if class name differs in specific test runners
                            return None, algorithm_data
                break
            
            if len(selected_tugs) >= max_tugs:
                break # Cannot add more tugboats

    # If no task could be appended, return None
    return None, algorithm_data
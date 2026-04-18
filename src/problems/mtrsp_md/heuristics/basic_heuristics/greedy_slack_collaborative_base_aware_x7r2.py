import random
import math
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_base_aware_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on:
    1. Identifying tasks with tight time windows and high horsepower requirements.
    2. Prioritizing 'Seed' tugboats from the nearest base to minimize transit fuel.
    3. Iterative collaborative assignment to satisfy min_horsepower with minimal excess capacity.
    4. Dynamic time-propagation to maintain feasibility.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    t_s = problem_state['task_service_time']
    hp_k = problem_state['tugboat_horsepower']
    base_assignment = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Task Priorities (Weighting Time Window Tightness and HP demand)
    # Instance 35 shows low differentiation, suggesting a need for better task ordering.
    task_scores = []
    for tid in uncompleted_tasks:
        idx = tid # tid is 0-indexed in our loop, but tasks in model are 1-indexed
        task_id = tid + 1
        window_width = b_s[idx] - a_s[idx]
        hp_req = task_min_hp[idx]
        # Score: Lower window width and higher HP get priority
        score = hp_req / (window_width + 0.1) 
        task_scores.append((score, task_id))
    
    # Sort tasks by priority score descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Track Tugboat Availability
    # Calculate current location and time for each tugboat
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [base_assignment[k] for k in range(num_tugboats)] # Start at base origin node
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        if not route:
            tugboat_times[k] = 0.0
            tugboat_locs[k] = base_assignment[k]
        else:
            last_task = route[-1]
            tugboat_times[k] = current_sol.task_start_times[last_task] + t_s[last_task - 1]
            tugboat_locs[k] = last_task

    # 5. Try to find the best task to insert
    for _, task_id in task_scores:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Candidate tugboats: those that can reach the task within time window
        candidates = []
        for k in range(num_tugboats):
            # Check if tugboat k already assigned to this task (shouldn't happen with uncompleted_tasks)
            if task_id in current_sol.routes[k]:
                continue
            
            # Travel time from current location to task entrance
            loc_from = str(tugboat_locs[k])
            loc_to = str(task_id)
            travel_key = f"{loc_from}_{loc_to}"
            
            travel_time = time_matrix.get(travel_key, 100.0)
            arrival_time = max(a_s[idx], tugboat_times[k] + travel_time)
            
            if arrival_time <= b_s[idx]:
                # Calculate "cost" for this tugboat: transit time + fuel factor
                # We prefer tugboats that arrive earlier or are already close
                cost = arrival_time + (travel_time * 0.5)
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'cost': cost,
                    'hp': hp_k[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates by cost
        candidates.sort(key=lambda x: x['cost'])
        
        # Try to pick a subset of candidates to satisfy HP
        selected_k = []
        total_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_k.append(cand['id'])
            total_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if total_hp >= req_hp:
                break
            if len(selected_k) >= max_vessels:
                break
        
        # If requirements met, create operator
        if total_hp >= req_hp and len(selected_k) <= max_vessels:
            # Check if returning to base is feasible (C11: planning horizon)
            feasible_return = True
            for k_id in selected_k:
                # Task exit to base return node
                base_id = base_assignment[k_id]
                dest_node = num_tasks + abs(base_id)
                return_key = f"{task_id}_{dest_node}"
                return_travel = time_matrix.get(return_key, 0.0)
                if latest_arrival + t_s[idx] + return_travel > problem_state['planning_horizon']:
                    feasible_return = False
                    break
            
            if feasible_return:
                # Use AppendTaskOperator for the selected tugboats
                return AppendTaskOperator(
                    tugboat_ids=selected_k,
                    task_id=task_id,
                    start_time=latest_arrival
                ), algorithm_data

    # 6. Fallback: If no task can be appended, return None
    return None, algorithm_data
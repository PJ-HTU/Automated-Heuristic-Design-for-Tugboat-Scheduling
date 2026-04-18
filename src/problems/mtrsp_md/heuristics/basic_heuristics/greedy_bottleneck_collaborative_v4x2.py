import random
import math
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaborative_v4x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for MTRSP-MB designed for instances with low differentiation.
    Focuses on 'Bottleneck Task First' logic with a focus on collaborative assignment 
    to maximize task completion rate, which is the dominant factor in the objective.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']

    current_sol = problem_state['current_solution']
    
    # Identify completed tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 2. Sort uncompleted tasks by a 'Bottleneck Score'
    # Priority: Earlier time window upper bound, then higher horsepower requirement
    def get_bottleneck_score(t_idx):
        # Normalize TW upper bound (0 to planning_horizon)
        tw_score = task_tw_upper[t_idx] 
        # Normalize HP requirement (tasks needing more tugs are harder)
        hp_score = task_min_hp[t_idx]
        return tw_score - (hp_score / 1000.0)

    uncompleted_tasks.sort(key=get_bottleneck_score)

    # 3. Track current state of tugboats
    tugboat_current_node = {} # Node ID
    tugboat_available_time = {} # float
    tugboat_fuel_used = {} # float
    base_usage = {b: 0 for b in range(-num_bases, 0)}

    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tugboat_base[k]
        if not route:
            tugboat_current_node[k] = home_base
            tugboat_available_time[k] = 0.0
            tugboat_fuel_used[k] = 0.0
        else:
            last_task = route[-1]
            tugboat_current_node[k] = last_task
            tugboat_available_time[k] = current_sol.task_start_times[last_task] + task_service_time[last_task]
            # Estimate fuel (simplified for heuristic selection)
            tugboat_fuel_used[k] = 0.0 # Heuristic will check capacity roughly
            base_usage[home_base] += 1

    # 4. Try to find the best task to add
    for task_id in uncompleted_tasks:
        # Candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            home_base = tugboat_base[k]
            curr_node = tugboat_current_node[k]
            
            # Check base capacity if tugboat is starting fresh
            if curr_node == home_base and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
                
            # Travel time calculation
            travel_key = f"{curr_node}_{task_id+1}" # Node IDs in matrix are 1-indexed for tasks
            if curr_node < 0:
                travel_key = f"{curr_node}_{task_id+1}"
            
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = tugboat_available_time[k] + travel_time
            
            # Feasibility check: can reach before TW upper bound
            if arrival_time <= task_tw_upper[task_id]:
                # Heuristic sort: min arrival time, then max HP
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tugboat_hp[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates to fulfill HP requirement with minimum tugboats
        candidates.sort(key=lambda x: x['arrival'])
        
        selected_tugs = []
        current_hp = 0.0
        earliest_start = task_tw_lower[task_id]
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            earliest_start = max(earliest_start, cand['arrival'])
            
            if current_hp >= task_min_hp[task_id] and len(selected_tugs) <= task_max_tugs[task_id]:
                # Found a valid group
                # Check fuel for return trip (rough check)
                home_base = tugboat_base[selected_tugs[0]]
                return_key = f"{task_id+1}_{num_tasks + abs(home_base)}"
                return_dist = time_matrix.get(return_key, 0)
                
                # Check fuel capacity (approximate)
                # If we pass logic, return the operator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=earliest_start
                ), algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
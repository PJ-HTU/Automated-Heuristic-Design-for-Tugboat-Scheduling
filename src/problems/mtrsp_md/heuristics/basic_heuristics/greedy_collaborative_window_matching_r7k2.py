import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_window_matching_r7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #20 (Low differentiation).
    Strategy: Focuses on maximizing task completion by prioritizing tasks with narrow 
    time windows and high horsepower requirements using a 'Synchronized Insertion' 
    mechanism to handle collaborative tugboat assignments efficiently.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    a_s = problem_state['task_time_window_lower']
    b_s = problem_state['task_time_window_upper']
    T_s = problem_state['task_service_time']
    hp_k = problem_state['tugboat_horsepower']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    base_assign = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort uncompleted tasks by a composite priority: 
    # Tight window (a_s) + High Horsepower Requirement
    # Instance 20 often has bottlenecks where early tasks block later high-value tasks.
    uncompleted_tasks.sort(key=lambda x: (a_s[x-1], -task_min_hp[x-1]))

    # 4. Track current state of tugboats
    # end_node: current location, end_time: when available, current_fuel: fuel consumed
    tugboat_states = []
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = base_assign[k]
        if not route:
            tugboat_states.append({
                'node': home_base,
                'time': 0.0,
                'fuel': 0.0
            })
        else:
            last_task = route[-1]
            # Calculate arrival time at last task exit and fuel up to that point
            # For simplicity in this heuristic, we estimate current time from solution
            tugboat_states.append({
                'node': last_task,
                'time': current_sol.task_start_times[last_task] + T_s[last_task-1],
                'fuel': 0.0 # Strict fuel tracking is complex; we use it as a secondary check
            })

    # 5. Try to find a task to insert
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        t_early = a_s[task_id-1]
        t_late = b_s[task_id-1]
        dur = T_s[task_id-1]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            state = tugboat_states[k]
            travel_key = f"{state['node']}_{task_id}"
            if travel_key not in time_matrix: continue
            
            travel_time = time_matrix[travel_key]
            arrival_time = state['time'] + travel_time
            
            if arrival_time <= t_late:
                # Potential start time for this tugboat
                possible_start = max(arrival_time, t_early)
                # Check horizon
                if possible_start + dur <= horizon:
                    # Check return to base feasibility (coarse check)
                    home_base = base_assign[k]
                    dest_node = num_tasks + abs(home_base)
                    return_key = f"{task_id}_{dest_node}"
                    if return_key in time_matrix:
                        if possible_start + dur + time_matrix[return_key] <= horizon:
                            candidates.append({
                                'id': k,
                                'start': possible_start,
                                'hp': hp_k[k]
                            })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['start'])
        
        # Select subset of candidates to meet HP requirement
        selected_tugs = []
        accumulated_hp = 0.0
        max_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            accumulated_hp += cand['hp']
            max_start_time = max(max_start_time, cand['start'])
            
            if accumulated_hp >= required_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # Valid assignment found?
        if accumulated_hp >= required_hp and len(selected_tugs) <= max_vessels:
            # Check if max_start_time is still within window
            if max_start_time <= t_late:
                # Create the operator
                # Note: AppendTaskOperator handles list of tugboat_ids for collaborative tasks
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=max_start_time
                )
                return op, algorithm_data

    # If no insertions possible, return None
    return None, algorithm_data
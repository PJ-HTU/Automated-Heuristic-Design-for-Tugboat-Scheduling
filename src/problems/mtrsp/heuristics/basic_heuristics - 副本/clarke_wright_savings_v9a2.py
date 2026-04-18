from src.problems.mtrsp.components import *
import math
from typing import List, Dict, Union, Tuple

def clarke_wright_savings_v9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[Union[AppendTaskOperator, InsertTaskOperator], dict]:
    """
    A Clarke-Wright Savings-based heuristic for MTRSP.
    Focuses on global route structure by maximizing travel savings between tasks.
    """
    # 1. Extract necessary data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    tug_hp = problem_state['tugboat_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    
    get_unassigned = problem_state['get_unassigned_tasks']
    get_tug_state = problem_state['get_tug_state']
    compute_arrival = problem_state['compute_arrival_time']
    
    unassigned = get_unassigned()
    if not unassigned:
        return None, algorithm_data

    # 2. Calculate Savings for pairs of unassigned tasks
    # S_ij = Cost(0, i) + Cost(j, depot) - Cost(i, j)
    savings = []
    for i in unassigned:
        for j in unassigned:
            if i == j: continue
            
            key_0i = f"0_{i}"
            key_jn = f"{j}_{num_tasks + 1}"
            key_ij = f"{i}_{j}"
            
            if all(k in time_matrix for k in [key_0i, key_jn, key_ij]):
                s_val = time_matrix[key_0i] + time_matrix[key_jn] - time_matrix[key_ij]
                if s_val > 0:
                    savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 3. Find a feasible assignment based on top savings
    for _, task_i, task_j in savings:
        # Check if task_i is already at the end of some route
        target_tug = -1
        for k in range(num_tugs):
            state = get_tug_state(k)
            if state['current_location'] == task_i:
                target_tug = k
                break
        
        # If task_i is not at the end of a route, try starting a new route with task_i
        if target_tug == -1:
            # Look for an idle tugboat with enough HP (or part of it)
            idle_tugs = [k for k in range(num_tugs) if get_tug_state(k)['num_tasks_assigned'] == 0]
            if not idle_tugs: continue
            target_tug = max(idle_tugs, key=lambda k: tug_hp[k])

        # Evaluate appending task_j after task_i
        arrival_j = compute_arrival(target_tug, task_j)
        start_j = max(arrival_j, tw_lower[task_j-1])
        
        if start_j <= tw_upper[task_j-1]:
            # HP Check: Can this tug serve task_j?
            if tug_hp[target_tug] >= task_min_hp[task_j-1]:
                return AppendTaskOperator(tugboat_ids=target_tug, task_id=task_j, start_time=start_j), algorithm_data
            else:
                # Collaborative logic: Find partners for task_j
                needed_hp = task_min_hp[task_j-1] - tug_hp[target_tug]
                partners = []
                current_collab_hp = 0
                
                other_tugs = [k for k in range(num_tugs) if k != target_tug]
                # Prioritize idle tugs for collaboration
                other_tugs.sort(key=lambda k: (get_tug_state(k)['num_tasks_assigned'], -tug_hp[k]))
                
                for k in other_tugs:
                    p_arrival = compute_arrival(k, task_j)
                    if p_arrival <= tw_upper[task_j-1]:
                        partners.append(k)
                        current_collab_hp += tug_hp[k]
                        if current_collab_hp >= needed_hp:
                            all_tugs = [target_tug] + partners
                            final_start = max(start_j, max([compute_arrival(p, task_j) for p in partners]))
                            if final_start <= tw_upper[task_j-1]:
                                return AppendTaskOperator(tugboat_ids=all_tugs, task_id=task_j, start_time=final_start), algorithm_data
                            break

    # 4. Fallback: If no high-saving pairs work, try a simple spatial start
    for task_id in unassigned:
        for k in range(num_tugs):
            if get_tug_state(k)['num_tasks_assigned'] == 0:
                arr = compute_arrival(k, task_id)
                st = max(arr, tw_lower[task_id-1])
                if st <= tw_upper[task_id-1] and tug_hp[k] >= task_min_hp[task_id-1]:
                    return AppendTaskOperator(tugboat_ids=k, task_id=task_id, start_time=st), algorithm_data

    return None, algorithm_data
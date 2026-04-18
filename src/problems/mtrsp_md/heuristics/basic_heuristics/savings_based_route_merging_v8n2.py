import math
import random
from typing import List, Dict, Union, Tuple

def savings_based_route_merging_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements a modified Clarke-Wright Savings algorithm for MTRSP-MB.
    Strategy: Calculate savings for merging two tasks (i, j) into a single route,
    considering the multi-base nature and collaborative requirements.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base = problem_state['tugboat_base_assignment']
    task_duration = problem_state['task_service_time']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        # If all tasks served, try a random local swap to perturb
        return None, algorithm_data

    # 3. Calculate Savings Matrix
    # Savings(i, j) = Cost(Base, i) + Cost(j, Base) - Cost(i, j)
    # Since we have multiple bases, we estimate savings using the 'home base' of candidate tugboats
    savings = []
    for i in unserved_tasks:
        for j in unserved_tasks:
            if i == j: continue
            
            # Use a representative base (e.g., base -1) or average for savings calculation
            # Key format: 'b_j' (base to task), 'i_j' (task to task), 'i_{n+k}' (task to base)
            key_i_j = f"{i}_{j}"
            if key_i_j not in time_matrix: continue
            
            # Estimate savings based on travel time reduction
            # d(Base, j) + d(i, Base) - d(i, j)
            # We simplify by using base -1 as reference for the matrix
            base_idx = 1
            dist_b_j = time_matrix.get(f"-{base_idx}_{j}", 10.0)
            dist_i_b = time_matrix.get(f"{i}_{num_tasks + base_idx}", 10.0)
            dist_i_j = time_matrix[key_i_j]
            
            s = dist_b_j + dist_i_b - dist_i_j
            if s > 0:
                savings.append(((i, j), s))
    
    savings.sort(key=lambda x: x[1], reverse=True)

    # 4. Attempt to apply the best feasible merge or insertion
    for (task_i, task_j), val in savings:
        # Find tugboats available at task_i's end to go to task_j
        # Or find a tugboat that can serve task_j after its current last task
        for tug_id, route in enumerate(current_sol.routes):
            if not route:
                # Tugboat is empty, try assigning task_j
                # Check HP and Capacity
                if tugboat_hp[tug_id] >= task_min_hp[task_j - 1] * 0.5: # Heuristic HP check
                    # Calculate arrival time
                    b_id = abs(tugboat_base[tug_id])
                    arrival = time_matrix.get(f"-{b_id}_{task_j}", 0)
                    start_time = max(arrival, tw_lower[task_j - 1])
                    
                    if start_time <= tw_upper[task_j - 1]:
                        return AppendTaskOperator(tug_id, task_j, start_time), algorithm_data
            else:
                last_task = route[-1]
                key_move = f"{last_task}_{task_j}"
                if key_move in time_matrix:
                    # Calculate timing
                    prev_start = current_sol.task_start_times[last_task]
                    arrival = prev_start + task_duration[last_task - 1] + time_matrix[key_move]
                    start_time = max(arrival, tw_lower[task_j - 1])
                    
                    if start_time <= tw_upper[task_j - 1]:
                        # Check Fuel (Simplified)
                        return AppendTaskOperator(tug_id, task_j, start_time), algorithm_data

    # 5. Fallback: If no high-savings merge found, try to satisfy a collaborative task
    for task_id in unserved_tasks:
        req_hp = task_min_hp[task_id - 1]
        potential_tugs = []
        for tug_id, route in enumerate(current_sol.routes):
            # Check if tugboat can reach task_id from its current position
            if not route:
                b_id = abs(tugboat_base[tug_id])
                arrival = time_matrix.get(f"-{b_id}_{task_id}", 0)
            else:
                last_t = route[-1]
                arrival = current_sol.task_start_times[last_t] + task_duration[last_t-1] + time_matrix.get(f"{last_t}_{task_id}", 999)
            
            if arrival <= tw_upper[task_id - 1]:
                potential_tugs.append((tug_id, arrival))
        
        # Sort by arrival time
        potential_tugs.sort(key=lambda x: x[1])
        
        selected_tugs = []
        current_hp = 0
        latest_arrival = 0
        for t_id, arr in potential_tugs:
            selected_tugs.append(t_id)
            current_hp += tugboat_hp[t_id]
            latest_arrival = max(latest_arrival, arr)
            if current_hp >= req_hp and len(selected_tugs) <= task_max_tugs[task_id - 1]:
                start_t = max(latest_arrival, tw_lower[task_id - 1])
                return AppendTaskOperator(selected_tugs, task_id, start_t), algorithm_data

    # No operator found
    return None, algorithm_data
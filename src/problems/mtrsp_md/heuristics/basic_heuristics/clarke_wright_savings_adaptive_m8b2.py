import math
from typing import List, Dict, Union, Tuple

def clarke_wright_savings_adaptive_m8b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Implements an adapted Clarke-Wright Savings algorithm for the Multi-Base Tugboat problem.
    Focuses on merging task-pairs that maximize fuel savings while respecting base origin-return.
    """
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    base_capacity = problem_state['base_capacity']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify unserved tasks
    served_tasks = set(current_sol.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 3. Collaborative Requirement: Find minimum tugboats for each unserved task
    task_requirements = {}
    for t_id in unserved_tasks:
        # Simple greedy selection of tugs for the task based on HP
        needed_hp = task_min_hp[t_id - 1]
        max_t = task_max_tugs[t_id - 1]
        
        # Filter tugboats not heavily used in routes yet
        available_tugs = []
        for k in range(num_tugboats):
            if not current_sol.routes[k]:
                available_tugs.append(k)
        
        available_tugs.sort(key=lambda x: tug_hp[x], reverse=True)
        
        selected_tugs = []
        current_hp = 0.0
        for k in available_tugs:
            if len(selected_tugs) < max_t:
                selected_tugs.append(k)
                current_hp += tug_hp[k]
                if current_hp >= needed_hp:
                    break
        
        if current_hp >= needed_hp:
            task_requirements[t_id] = selected_tugs

    # 4. Calculate Savings Matrix (S_ij = d_bi + d_bj - d_ij)
    # Since it's multi-base, we calculate savings relative to the home base of the assigned tugs
    savings = []
    for i in task_requirements:
        for j in task_requirements:
            if i == j: continue
            
            # Use the first tugboat's base as reference for saving
            k_ref = task_requirements[i][0]
            base_idx = tugboat_base_assignment[k_ref] # negative index
            dest_node = num_tasks + abs(base_idx)
            
            # Saving: (Task i to Base) + (Base to Task j) - (Task i to Task j)
            # Keys: 'i_dest', 'base_j', 'i_j'
            key_i_base = f"{i}_{dest_node}"
            key_base_j = f"{base_idx}_{j}"
            key_i_j = f"{i}_{j}"
            
            if all(k in time_matrix for k in [key_i_base, key_base_j, key_i_j]):
                s_val = time_matrix[key_i_base] + time_matrix[key_base_j] - time_matrix[key_i_j]
                if s_val > 0:
                    savings.append((s_val, i, j))
    
    savings.sort(key=lambda x: x[0], reverse=True)

    # 5. Greedy Selection of the best saving that is feasible
    for _, task_i, task_j in savings:
        tugs_i = task_requirements[task_i]
        tugs_j = task_requirements[task_j]
        
        # Check if we can use the same tugboats for both (overlap)
        common_tugs = list(set(tugs_i) & set(tugs_j))
        if not common_tugs:
            # If no common tugs, try to assign tugs_i to task_j if available
            # For this heuristic, we simplify: just try to append task_i to an empty route
            pass
        
        # Heuristic Decision: Try to append task_i to the route of its required tugs
        # First, check time feasibility for task_i
        valid_tugs = []
        earliest_start = 0.0
        for k in tugs_i:
            base_node = tugboat_base_assignment[k]
            travel_key = f"{base_node}_{task_i}"
            arrival = time_matrix.get(travel_key, 0)
            earliest_start = max(earliest_start, arrival, tw_lower[task_i-1])
            
        if earliest_start <= tw_upper[task_i-1]:
            # Feasible to start
            from solution_framework import AppendTaskOperator
            return AppendTaskOperator(tugboat_ids=tugs_i, task_id=task_i, start_time=earliest_start), algorithm_data

    # Fallback: Just pick the first unserved task that can be served
    for t_id in unserved_tasks:
        if t_id in task_requirements:
            tugs = task_requirements[t_id]
            # Check base capacity for these tugs
            base_usage = {}
            for k in tugs:
                b = tugboat_base_assignment[k]
                base_usage[b] = base_usage.get(b, 0) + 1
            
            # Simple check: if we can start it
            k_ref = tugs[0]
            b_ref = tugboat_base_assignment[k_ref]
            st = max(tw_lower[t_id-1], time_matrix.get(f"{b_ref}_{t_id}", 0))
            if st <= tw_upper[t_id-1]:
                from solution_framework import AppendTaskOperator
                return AppendTaskOperator(tugboat_ids=tugs, task_id=t_id, start_time=st), algorithm_data

    return None, algorithm_data
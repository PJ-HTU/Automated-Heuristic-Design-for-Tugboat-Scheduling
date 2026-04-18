from src.problems.mtrsp.components import AppendTaskOperator, Solution
import math

def clarke_wright_robust_v2f9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    An enhanced Clarke-Wright Savings heuristic for MTRSP that prioritizes feasibility.
    Fixes:
    1. Horsepower requirements (collaborative tasks).
    2. Synchronized start times for multi-tugboat assignments.
    3. Robust validation before returning operators.
    """
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    time_matrix = problem_state['time_matrix']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    tug_hp = problem_state['tugboat_horsepower']
    
    unassigned = problem_state['get_unassigned_tasks']()
    if not unassigned:
        return None, algorithm_data

    # 1. Pre-calculate Savings S(i, j)
    savings = []
    depot_end = str(num_tasks + 1)
    for i in range(1, num_tasks + 1):
        for j in range(1, num_tasks + 1):
            if i == j: continue
            keys = [f"0_{i}", f"{j}_{depot_end}", f"{i}_{j}"]
            if all(k in time_matrix for k in keys):
                s_val = time_matrix[f"0_{i}"] + time_matrix[f"{j}_{depot_end}"] - time_matrix[f"{i}_{j}"]
                if s_val > 0:
                    savings.append(((i, j), s_val))
    savings.sort(key=lambda x: x[1], reverse=True)

    # Helper: Try to find a group of tugboats to satisfy task requirements
    def find_feasible_assignment(task_id, candidate_tug_indices):
        min_hp = task_min_hp[task_id - 1]
        max_tugs = task_max_tugs[task_id - 1]
        win_low = problem_state['task_time_window_lower'][task_id - 1]
        win_high = problem_state['task_time_window_upper'][task_id - 1]
        
        # Sort tugboats by arrival time at task_id to minimize waiting
        tug_arrivals = []
        for k in candidate_tug_indices:
            arr = problem_state['compute_arrival_time'](k, task_id)
            tug_arrivals.append((k, arr))
        tug_arrivals.sort(key=lambda x: x[1])
        
        # Greedy selection of tugboats to meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for k, arr in tug_arrivals:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_arrival = max(latest_arrival, arr)
            
            if current_hp >= min_hp:
                if len(selected_tugs) <= max_tugs:
                    start_time = max(latest_arrival, win_low)
                    if start_time <= win_high:
                        # Check global feasibility (fuel and planning horizon)
                        op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=start_time)
                        if problem_state['validation_solution'](op.run(problem_state['current_solution'])):
                            return op
                break # Cannot satisfy with this specific sorted group
        return None

    # 2. Strategy: Follow Savings Links
    # Attempt to link a tugboat currently at 'i' to an unassigned task 'j'
    tug_states = [problem_state['get_tugboat_state'](k) for k in range(num_tugs)]
    
    for (i, j), _ in savings:
        if j not in unassigned:
            continue
        
        # Identify tugboats currently at 'i'
        tugs_at_i = [k for k, state in enumerate(tug_states) if state['current_location'] == i]
        if not tugs_at_i:
            continue
            
        # Try to use tugs at 'i' plus any other available tugs to satisfy task j
        # (Prioritize tugs at 'i' to realize the savings)
        other_tugs = [k for k in range(num_tugs) if k not in tugs_at_i]
        op = find_feasible_assignment(j, tugs_at_i + other_tugs)
        if op:
            return op, algorithm_data

    # 3. Fallback: Standard Greedy Assignment
    # If savings links fail, try to assign any unassigned task to any available tugboats
    # Sort tasks by earliest window to maintain temporal flow
    unassigned_sorted = sorted(unassigned, key=lambda x: problem_state['task_time_window_lower'][x-1])
    
    for tid in unassigned_sorted:
        # Try all tugboats as candidates
        op = find_feasible_assignment(tid, list(range(num_tugs)))
        if op:
            return op, algorithm_data

    return None, algorithm_data
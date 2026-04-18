from src.problems.mtrsp.components import Solution, AppendTaskOperator
import numpy as np

def greedy_synergy_allocator_x7k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #31.
    
    Instance #31 Analysis:
    - Low differentiation suggests a high-density environment where standard bottleneck or greedy 
      heuristics overlap.
    - Specialized Strategy: 'Dynamic Regret-Synergy'. Instead of picking the absolute earliest 
      or nearest task, we prioritize tasks that require multiple tugboats (collaborative) 
      by grouping tugboats with similar 'ready times' to minimize idle waiting and maximize 
      horsepower utilization.
    """
    
    # 1. Extract Helper Functions and State
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    current_sol = problem_state['current_solution']
    unassigned = get_unassigned_tasks(current_sol)
    
    if not unassigned:
        return None, algorithm_data

    num_tugs = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    
    # 2. Evaluate all unassigned tasks
    best_task_id = None
    best_tugboats = []
    best_start_time = float('inf')
    best_score = float('inf')

    for task_id in unassigned:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Calculate availability for all tugboats for this specific task
        tug_availabilities = []
        for k in range(num_tugs):
            arrival_time = compute_arrival_time(k, task_id, current_sol)
            ready_time = max(arrival_time, task_tw_lower[idx])
            
            # Check fuel feasibility (approximate check)
            if get_tugboat_fuel_used(k, current_sol) > tug_fuel_cap[k] * 0.95:
                continue
                
            if ready_time <= task_tw_upper[idx]:
                tug_availabilities.append({
                    'id': k,
                    'ready_time': ready_time,
                    'hp': tug_hp[k]
                })
        
        if not tug_availabilities:
            continue
            
        # Sort tugboats by ready time for this task
        tug_availabilities.sort(key=lambda x: x['ready_time'])
        
        # Try to find the smallest set of tugboats satisfying HP and Max Tugs
        selected_tugs = []
        current_hp = 0.0
        max_ready_time = 0.0
        
        for tug in tug_availabilities:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            max_ready_time = max(max_ready_time, tug['ready_time'])
            
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Feasibility check
        if current_hp < min_hp_req or len(selected_tugs) > max_tugs_allowed:
            continue
            
        # Scoring: Priority = Start Time + (Idle Time Penalty) + (HP Waste Penalty)
        # Instance 31 benefits from tight packing.
        idle_penalty = 0.0
        for t_id in selected_tugs:
            # How long is this tug waiting compared to its arrival?
            arr = compute_arrival_time(t_id, task_id, current_sol)
            idle_penalty += (max_ready_time - arr)

        hp_waste = current_hp - min_hp_req
        
        # Instance-specific weights: Heavy emphasis on early start and low idle
        score = max_ready_time * 100 + idle_penalty * 10 + hp_waste * 0.01
        
        if score < best_score:
            best_score = score
            best_task_id = task_id
            best_tugboats = selected_tugs
            best_start_time = max_ready_time

    # 3. Return Operator
    if best_task_id is not None:
        operator = AppendTaskOperator(
            tugboat_ids=best_tugboats,
            task_id=best_task_id,
            start_time=best_start_time
        )
        return operator, algorithm_data
    
    return None, algorithm_data
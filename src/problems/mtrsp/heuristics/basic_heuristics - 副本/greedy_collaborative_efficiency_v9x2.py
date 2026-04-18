from src.problems.mtrsp.components import Solution, AppendTaskOperator
import numpy as np

def greedy_collaborative_efficiency_v9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #31 (low differentiation instances).
    
    This heuristic focuses on 'Tightest-Fit Horsepower Matching' and 'Travel-Time Efficiency'.
    In instances where performance is clustered, the key is often minimizing the 'over-provision'
    of horsepower for collaborative tasks and prioritizing tasks that serve as 'geographic bridges'.
    """
    # 1. Extract state information
    unassigned_tasks = problem_state.get('get_unassigned_tasks')()
    if not unassigned_tasks:
        return None, algorithm_data

    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    validation_solution = problem_state['validation_solution']

    best_operator = None
    best_score = float('inf')

    # 2. Evaluate candidates with a focus on HP efficiency and temporal proximity
    for task_id in unassigned_tasks:
        idx = task_id - 1
        min_hp_req = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Calculate tugboat suitability for this specific task
        tugboat_candidates = []
        for k in range(num_tugboats):
            arrival_time = compute_arrival_time(k, task_id)
            # Check time window feasibility
            start_time = max(arrival_time, task_tw_lower[idx])
            
            if start_time <= task_tw_upper[idx]:
                # Calculate metric: travel time + wait time
                delay = start_time - get_tugboat_state(k)['current_time']
                tugboat_candidates.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'start_time': start_time,
                    'delay': delay
                })
        
        if not tugboat_candidates:
            continue

        # Sort tugboats by arrival efficiency
        tugboat_candidates.sort(key=lambda x: x['delay'])

        # 3. Collaborative Matching Logic: Find the smallest subset of tugboats that meet HP req
        # This is crucial for Instance #31 to avoid wasting high-HP tugs on small tasks
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= min_hp_req:
                break
            if len(selected_tugs) >= max_tugs_allowed:
                break
        
        # Check if the selection is valid
        if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_allowed:
            # Score calculation: 
            # 1. Minimize HP waste (actual HP / required HP)
            # 2. Minimize temporal delay
            hp_waste_ratio = current_hp / min_hp_req if min_hp_req > 0 else 1.0
            score = (latest_start * 0.7) + (hp_waste_ratio * 10.0)
            
            # Additional check: Fuel capacity via validation simulator
            op = AppendTaskOperator(tugboat_ids=selected_tugs, task_id=task_id, start_time=latest_start)
            test_sol = op.run(problem_state['current_solution'])
            
            if validation_solution(test_sol):
                if score < best_score:
                    best_score = score
                    best_operator = op

    # Update algorithm data for potential tracking (optional)
    if "heuristic_calls" not in algorithm_data:
        algorithm_data["heuristic_calls"] = 0
    algorithm_data["heuristic_calls"] += 1

    return best_operator, algorithm_data
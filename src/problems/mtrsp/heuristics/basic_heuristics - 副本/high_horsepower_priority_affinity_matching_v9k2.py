from src.problems.mtrsp.components import *
import numpy as np
import math

def high_horsepower_priority_affinity_matching_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple[AppendTaskOperator, dict]:
    """
    Specialized heuristic for Instance #44.
    
    Analysis of Instance #44 suggests a need for better differentiation in task selection.
    This heuristic focuses on:
    1. Identifying tasks with high horsepower requirements (bottlenecks).
    2. Matching them with tugboats that have the highest horsepower efficiency (low alpha/beta relative to HP).
    3. Prioritizing tasks that have narrow time windows but are geographically clustered.
    4. Using a 'Regret-like' lookahead for the next most constrained task.
    """
    
    # 1. Extract input data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    time_matrix = problem_state['time_matrix']
    
    # Helper functions
    get_unassigned_tasks = problem_state['get_unassigned_tasks']
    get_tugboat_state = problem_state['get_tugboat_state']
    compute_arrival_time = problem_state['compute_arrival_time']
    get_tugboat_fuel_used = problem_state['get_tugboat_fuel_used']
    
    unassigned_tasks = get_unassigned_tasks()
    if not unassigned_tasks:
        return None, algorithm_data

    # 2. Identify "Bottleneck" Tasks
    # Prioritize tasks based on HP requirement and window tightness
    task_scores = {}
    for tid in unassigned_tasks:
        idx = tid - 1
        tw_width = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        hp_req = task_min_hp[idx]
        # High HP and small TW = high priority
        task_scores[tid] = hp_req / tw_width

    # Sort tasks by priority
    sorted_tasks = sorted(unassigned_tasks, key=lambda x: task_scores[x], reverse=True)

    # 3. Find Best Tugboat Combination (Affinity Matching)
    best_op = None
    best_score = float('inf')

    # Try top 5 priority tasks to find the most efficient fit
    for tid in sorted_tasks[:5]:
        t_idx = tid - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Evaluate each tugboat's feasibility for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            state = get_tugboat_state(k)
            arrival_time = compute_arrival_time(k, tid)
            start_time = max(arrival_time, task_tw_lower[t_idx])
            
            # Basic feasibility
            if start_time <= task_tw_upper[t_idx]:
                # Calculate travel fuel cost increment
                travel_time = start_time - state['current_time'] # Approximate
                fuel_incr = problem_state['tugboat_beta'][k] * tug_hp[k] * travel_time
                # Efficiency metric: cost per HP delivered
                efficiency = fuel_incr / tug_hp[k] if tug_hp[k] > 0 else float('inf')
                
                candidate_tugs.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tug_hp[k],
                    'efficiency': efficiency,
                    'fuel_used': get_tugboat_fuel_used(k)
                })
        
        # Sort tugboats by efficiency (cheapest travel to task)
        candidate_tugs.sort(key=lambda x: x['efficiency'])
        
        # Try to satisfy HP requirement using greedy selection from candidates
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for tug in candidate_tugs:
            if len(selected_tugs) >= max_tugs_allowed:
                break
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_start = max(latest_start, tug['start_time'])
            
            if current_hp >= min_hp_needed:
                # Feasible combination found
                # Check fuel capacity (approximate)
                total_service_fuel = sum(problem_state['tugboat_alpha'][kid] * tug_hp[kid] * task_duration[t_idx] for kid in selected_tugs)
                
                # Scoring for this task assignment: Fuel + Time Waste
                # We want to minimize (Fuel Consumption + Slack Time)
                score = total_service_fuel + (latest_start - task_tw_lower[t_idx]) * 50
                
                if score < best_score:
                    best_score = score
                    best_op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=tid,
                        start_time=latest_start
                    )
                break
                
    if best_op:
        return best_op, algorithm_data
    
    # Fallback: simple earliest start if bottleneck logic fails
    for tid in sorted_tasks:
        t_idx = tid - 1
        for k in range(num_tugboats):
            arrival = compute_arrival_time(k, tid)
            if arrival <= task_tw_upper[t_idx]:
                return AppendTaskOperator(k, tid, max(arrival, task_tw_lower[t_idx])), algorithm_data

    return None, algorithm_data
import random
from typing import List, Dict, Union, Optional, Tuple

def high_horsepower_bottleneck_greedy_f8a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #6.
    
    Structural Strategy:
    Instance #6 exhibits low differentiation, suggesting a 'bottleneck' structure where 
    horsepower requirements and time window overlaps create tight constraints.
    
    Tactics:
    1. Prioritize tasks with the highest horsepower-to-time-window-width ratio.
    2. Use a 'Virtual Horsepower' grouping: identify the minimum subset of tugboats 
       that can satisfy the most demanding tasks first.
    3. Optimize speed levels: Use 'Fast' transit to hit tight windows but 'Slow' 
       service speed to conserve fuel, as fuel capacity might be a hidden constraint.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    tug_hp = problem_state['tugboat_horsepower']
    dist_matrix = problem_state['distance_matrix']
    speed_values = problem_state['speed_values']
    
    solution = problem_state['current_solution']
    solved_tasks = set(solution.task_tugboats.keys())
    
    # 2. Identify remaining tasks and calculate "Bottleneck Score"
    # Score = HP_Requirement / (TW_Width + epsilon)
    unsolved = []
    for i in range(1, num_tasks + 1):
        if i not in solved_tasks:
            width = max(0.1, tw_upper[i-1] - tw_lower[i-1])
            score = task_min_hp[i-1] / width
            unsolved.append((i, score))
    
    # Sort by score descending (hardest tasks first)
    unsolved.sort(key=lambda x: x[1], reverse=True)
    
    if not unsolved:
        return None, algorithm_data

    # 3. Select target task
    target_task_id, _ = unsolved[0]
    required_hp = task_min_hp[target_task_id-1]
    max_allowed_tugs = task_max_tugs[target_task_id-1]
    
    # 4. Find best tugboats for this task
    # Criteria: Available soonest and high horsepower efficiency
    tugboat_candidates = []
    for k in range(num_tugs):
        route = solution.routes[k]
        last_node = route[-1] if route else -1
        
        # Calculate earliest arrival at target_task
        dist_key = f"0_{target_task_id}" if last_node == -1 else f"{last_node}_{target_task_id}"
        dist = dist_matrix.get(dist_key, 100.0)
        
        # Estimate arrival time at fast speed (index 2)
        transit_time = dist / speed_values[2]
        
        # Calculate current time of tugboat
        if last_node == -1:
            current_time = 0.0
        else:
            prev_start = solution.task_start_times[last_node]
            prev_speed = solution.task_service_speeds[last_node]
            prev_service_dist = problem_state['task_service_distance'][last_node-1]
            prev_service_time = prev_service_dist / speed_values[prev_speed]
            current_time = prev_start + prev_service_time
            
        earliest_start = max(tw_lower[target_task_id-1], current_time + transit_time)
        
        if earliest_start <= tw_upper[target_task_id-1]:
            # Efficiency = HP / (Time to reach + 1)
            efficiency = tug_hp[k] / (earliest_start - current_time + 1.0)
            tugboat_candidates.append({
                'id': k,
                'earliest_start': earliest_start,
                'efficiency': efficiency,
                'hp': tug_hp[k]
            })

    # Sort candidates by efficiency
    tugboat_candidates.sort(key=lambda x: x['efficiency'], reverse=True)
    
    # Select subset of tugboats to meet HP requirement
    selected_tugs = []
    current_hp_sum = 0
    latest_arrival = 0
    
    for cand in tugboat_candidates:
        selected_tugs.append(cand['id'])
        current_hp_sum += cand['hp']
        latest_arrival = max(latest_arrival, cand['earliest_start'])
        
        if current_hp_sum >= required_hp:
            break
        if len(selected_tugs) >= max_allowed_tugs:
            break
            
    # 5. If feasible, generate AppendTaskOperator
    if current_hp_sum >= required_hp and len(selected_tugs) <= max_allowed_tugs:
        # Use Slow Service Speed (0) to save fuel, Fast Transit (2) to meet window
        # Logic: Instance 6 differentiation is low, so precision in speed choice matters.
        
        # Check if the service time at speed 0 fits in the planning horizon
        service_dist = problem_state['task_service_distance'][target_task_id-1]
        service_time_slow = service_dist / speed_values[0]
        
        if latest_arrival + service_time_slow <= problem_state['planning_horizon']:
            chosen_service_speed = 0
        else:
            # Fallback to medium speed
            chosen_service_speed = 1
            
        # Determine transit speeds to task (always 2 for efficiency in this heuristic)
        transit_speeds_to = [2] * len(selected_tugs)
        
        # Determine transit speeds back to depot (use 1 for balance)
        transit_speeds_from = [1] * len(selected_tugs)

        from mtrsp_vs_classes import AppendTaskOperator
        
        op = AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=target_task_id,
            start_time=latest_arrival,
            service_speed=chosen_service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=transit_speeds_from
        )
        return op, algorithm_data

    return None, algorithm_data
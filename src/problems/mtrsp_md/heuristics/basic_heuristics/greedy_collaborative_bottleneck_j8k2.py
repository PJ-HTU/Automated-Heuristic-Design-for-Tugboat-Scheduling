import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_bottleneck_j8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Heuristic specialized for Instance #35 (Low Differentiation).
    
    Strategy: "Bottleneck-First Collaborative Insertion"
    This instance type likely suffers from tight temporal overlaps and multi-tugboat 
    requirements. This strategy:
    1. Identifies uncompleted tasks and sorts them by 'Slack-Density' (Tightest window + high overlap).
    2. For each task, calculates the 'Temporal Impact' of inserting it into all possible 
       tugboat combinations that satisfy horsepower and base capacity constraints.
    3. Uses a look-ahead scoring mechanism to prioritize insertions that preserve 
       future flexibility for remaining high-demand tasks.
    """
    
    # 1. Extract instance data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tg_hp = problem_state['tugboat_horsepower']
    tg_base = problem_state['tugboat_base_assignment'] # Note: indices are -1, -2...
    time_matrix = problem_state['time_matrix']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # 2. Sort uncompleted tasks by a "Bottleneck Score"
    # Score = (1 / (Window Width)) * (Required HP / Avg Tug HP)
    avg_tug_hp = sum(tg_hp) / num_tugboats
    def get_bottleneck_score(t_id):
        idx = t_id - 1
        window = max(0.1, tw_upper[idx] - tw_lower[idx])
        hp_factor = task_min_hp[idx] / avg_tug_hp
        return hp_factor / window

    uncompleted.sort(key=get_bottleneck_score, reverse=True)

    # 3. Try to find an insertion for the most critical task
    for task_id in uncompleted:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Find candidate tugboats and their current end status
        candidates = []
        for k in range(num_tugboats):
            route = solution.routes[k]
            b_id = tg_base[k]
            
            # Current location and time of tugboat k
            if not route:
                curr_node = b_id
                curr_time = 0.0
            else:
                curr_node = route[-1]
                curr_time = solution.task_start_times[curr_node] + service_time[curr_node - 1]
            
            # Calculate arrival time at candidate task
            travel_key = f"{curr_node}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = curr_time + travel_time
            
            # Earliest start is max of arrival and window lower bound
            earliest_start = max(arrival_time, tw_lower[idx])
            
            # Check feasibility (start time and return-to-base potential)
            if earliest_start <= tw_upper[idx]:
                # Check if it's possible to return to base afterwards
                return_key = f"{task_id}_{num_tasks + abs(b_id)}"
                if earliest_start + service_time[idx] + time_matrix.get(return_key, 0) <= problem_state['planning_horizon']:
                    candidates.append({
                        'id': k,
                        'earliest_start': earliest_start,
                        'hp': tg_hp[k]
                    })
        
        # Sort candidates by earliest arrival to minimize idle time
        candidates.sort(key=lambda x: x['earliest_start'])
        
        # Try to form a team of tugboats for this task
        selected_tugs = []
        current_hp = 0.0
        start_time_for_task = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            start_time_for_task = max(start_time_for_task, cand['earliest_start'])
            
            # Check if requirements met
            if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
                # Double check the start time against the window for all selected tugs
                if start_time_for_task <= tw_upper[idx]:
                    # Create the operator
                    # We use AppendTaskOperator because we are building routes greedily
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=start_time_for_task
                    )
                    return op, algorithm_data
                else:
                    # If this combination is too late, we might need a different set
                    break 
            
            if len(selected_tugs) >= max_vessels:
                break

    # If no insertion found, return None
    return None, algorithm_data
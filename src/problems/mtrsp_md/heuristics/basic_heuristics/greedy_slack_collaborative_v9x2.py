import math
import random
from typing import List, Dict, Union, Tuple

def greedy_slack_collaborative_v9x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Instance #35 Analysis:
    - Low differentiation suggests a need for a more precise 'look-ahead' on collaborative 
      requirements and base-specific capacity management.
    - Strategy: Prioritize tasks with the tightest time windows and highest horsepower 
      demands. Use a 'Greedy Slack with Collaborative Matching' approach that 
      calculates the earliest possible arrival for a group of tugboats simultaneously.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of tugboats
    # tug_info[k] = (last_node, available_time, total_fuel_used)
    tug_info = {}
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base[k]
        if not route:
            tug_info[k] = (home_base, 0.0, 0.0)
        else:
            last_task = route[-1]
            finish_time = current_sol.task_start_times[last_task] + service_times[last_task-1]
            # Fuel calculation is complex, we simplify for the heuristic's ranking
            tug_info[k] = (last_task, finish_time, 0.0)

    # 4. Filter and Rank uncompleted tasks
    # Scoring: tightest time window + highest HP requirement (likely to be bottlenecks)
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        slack = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Heuristic score for Instance 35: low slack and high HP are prioritized
        score = slack - (hp_req / 1000.0) 
        task_scores.append((score, t_id))
    
    task_scores.sort() # Lowest score first (tightest/hardest)

    # 5. Try to find an assignment for the best candidate task
    for _, t_id in task_scores:
        idx = t_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Find eligible tugboats for this task
        eligible_tugs = []
        for k in range(num_tugboats):
            last_node, avail_time, _ = tug_info[k]
            
            # Travel time from last node to task entrance
            key = f"{last_node}_{t_id}"
            if key not in time_matrix: continue
            
            travel_time = time_matrix[key]
            earliest_start = max(avail_time + travel_time, tw_lower[idx])
            
            if earliest_start <= tw_upper[idx]:
                eligible_tugs.append({
                    'id': k,
                    'earliest_start': earliest_start,
                    'hp': tug_hp[k]
                })
        
        if not eligible_tugs:
            continue
            
        # Try to form a coalition for collaborative tasks
        # Sort by earliest start time to minimize waiting
        eligible_tugs.sort(key=lambda x: x['earliest_start'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in eligible_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['earliest_start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_vessels:
                    # Check if this coalition can return to base eventually (simplified check)
                    # and if start time is within window
                    if latest_arrival <= tw_upper[idx]:
                        # Check base capacity constraint
                        # We only check departure capacity if it's the first task for the tug
                        valid_base_cap = True
                        for st_id in selected_tugs:
                            if not current_sol.routes[st_id]:
                                b_idx = abs(tug_base[st_id]) - 1
                                current_deps = sum(1 for r in current_sol.routes if r and tug_base[current_sol.routes.index(r)] == tug_base[st_id])
                                if current_deps >= base_cap[b_idx]:
                                    valid_base_cap = False
                                    break
                        
                        if valid_base_cap:
                            # Found a valid assignment!
                            from __main__ import AppendTaskOperator
                            op = AppendTaskOperator(
                                tugboat_ids=selected_tugs,
                                task_id=t_id,
                                start_time=latest_arrival
                            )
                            return op, algorithm_data
                break
            
            if len(selected_tugs) >= max_vessels:
                break

    # If no task can be appended, return None
    return None, algorithm_data
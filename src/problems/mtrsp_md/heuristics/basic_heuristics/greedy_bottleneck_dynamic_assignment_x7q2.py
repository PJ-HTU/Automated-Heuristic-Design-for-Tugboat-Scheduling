import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_dynamic_assignment_x7q2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Analysis of Instance #35 suggests a need for high-precision collaborative assignment.
    This heuristic focuses on:
    1. Identifying bottleneck tasks (narrow time windows + high HP requirements).
    2. Dynamic Tugboat Selection: Selecting a combination of tugboats from different bases 
       to minimize travel time while ensuring HP requirements are met.
    3. Temporal Slack Preservation: Scheduling tasks at the earliest possible time to 
       keep tugboats available for future overlapping tasks.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dur = problem_state['task_service_time']
    thp = problem_state['tugboat_horsepower']
    t_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    assigned_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify unassigned tasks and calculate "Bottleneck Score"
    # Score = HP_req / (TW_width + 0.1)
    unassigned = []
    for i in range(1, num_tasks + 1):
        if i not in assigned_tasks:
            tw_width = tw_upper[i-1] - tw_lower[i-1]
            score = task_min_hp[i-1] / (tw_width + 0.5)
            unassigned.append((i, score))
    
    # Sort by bottleneck score descending
    unassigned.sort(key=lambda x: x[1], reverse=True)
    
    if not unassigned:
        return None, algorithm_data

    # 3. Find the best tugboat combination for the most critical task
    for target_task, _ in unassigned:
        # Determine current state of each tugboat
        tugboat_info = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = t_base[k]
            
            if not route:
                # Tugboat is at base
                curr_node = base_id
                curr_time = 0.0
            else:
                # Tugboat is at the end of its last task
                curr_node = route[-1]
                # Start time + service time
                curr_time = current_sol.task_start_times[curr_node] + task_dur[curr_node-1]
            
            # Calculate arrival time at target_task
            travel_key = f"{curr_node}_{target_task}"
            travel_time = time_matrix.get(travel_key, 999.0)
            arrival_time = curr_time + travel_time
            
            # Earliest possible start for this specific tugboat
            possible_start = max(arrival_time, tw_lower[target_task-1])
            
            # Check if it can reach before time window closes
            if possible_start <= tw_upper[target_task-1]:
                tugboat_info.append({
                    'id': k,
                    'possible_start': possible_start,
                    'hp': thp[k],
                    'travel_dist': travel_time
                })
        
        # Sort candidates by arrival time and efficiency (HP/travel)
        tugboat_info.sort(key=lambda x: (x['possible_start'], x['travel_dist']))
        
        # Try to find a subset that satisfies HP and Max_Tugs
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in tugboat_info:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['possible_start'])
            
            if current_hp >= task_min_hp[target_task-1]:
                if len(selected_tugs) <= task_max_tugs[target_task-1]:
                    # Found a valid combination!
                    # Check fuel (simplified check for the operator)
                    # The operator will be rejected by the framework if fuel is violated,
                    # but we aim for high probability of success.
                    
                    # Create the operator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task,
                        start_time=latest_arrival
                    )
                    return op, algorithm_data
                else:
                    # Too many tugs required, try another task or strategy
                    break
        
    # If no task can be assigned with current resources
    return None, algorithm_data
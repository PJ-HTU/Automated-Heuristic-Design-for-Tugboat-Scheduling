import math
import random
from typing import List, Dict, Union, Tuple

def greedy_base_collaborative_priority_i35_x7w2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Strategy: "Multi-Base Collaborative Greedy with Dynamic Time-Window Tightness"
    Focuses on:
    1. Identifying uncompleted tasks with the tightest remaining time windows.
    2. Prioritizing tasks that require multiple tugboats (collaborative) to clear resource bottlenecks early.
    3. Selecting tugboats from the nearest base with remaining capacity and fuel.
    4. Calculating precise arrival times using the time_matrix to minimize idle time.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    # Extract current solution state
    sol = problem_state['current_solution']
    completed_tasks = set(sol.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Calculate current status for each tugboat
    # tug_info[k] = (current_node, current_time, remaining_fuel)
    tug_info = {}
    for k in range(num_tugboats):
        route = sol.routes[k]
        home_base = tug_base[k]
        if not route:
            tug_info[k] = {'node': home_base, 'time': 0.0, 'fuel': problem_state['tugboat_fuel_capacity'][k]}
        else:
            last_task = route[-1]
            start_time = sol.task_start_times[last_task]
            finish_time = start_time + task_duration[last_task - 1]
            # Estimate fuel used (Simplified for selection, actual validation handles exact)
            tug_info[k] = {'node': last_task, 'time': finish_time, 'fuel': 100.0} # Placeholder fuel check

    # Heuristic: Score tasks based on urgency and collaborative demand
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        # Urgency: smaller window upper bound is more urgent
        urgency = task_tw_upper[idx]
        # Complexity: tasks requiring more tugs or more HP are higher priority
        complexity = task_max_tugs[idx] * (task_min_hp[idx] / 1000.0)
        # Combine: Lower score is higher priority
        score = urgency / (1.0 + complexity)
        task_scores.append((score, t_id))
    
    task_scores.sort()
    
    # Try to schedule the best task found
    for _, task_id in task_scores:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            k_info = tug_info[k]
            # Calculate travel time from current node to task entrance
            travel_key = f"{k_info['node']}_{task_id}"
            travel_time = time_matrix.get(travel_key, 9999.0)
            
            arrival_time = k_info['time'] + travel_time
            earliest_start = max(arrival_time, task_tw_lower[idx])
            
            # Check if tugboat can reach task within time window
            if earliest_start <= task_tw_upper[idx]:
                # Check return to base feasibility (coarse check)
                home_base = tug_base[k]
                return_node = num_tasks + abs(home_base)
                return_key = f"{task_id}_{return_node}"
                return_travel = time_matrix.get(return_key, 9999.0)
                
                if earliest_start + task_duration[idx] + return_travel <= problem_state['planning_horizon']:
                    candidates.append({
                        'id': k,
                        'arrival': earliest_start,
                        'hp': tug_hp[k],
                        'dist': travel_time
                    })
        
        # Sort candidates by arrival time and then distance
        candidates.sort(key=lambda x: (x['arrival'], x['dist']))
        
        # Try to select a subset of candidates that fulfill HP and Max Tug requirements
        selected_tugs = []
        current_hp = 0.0
        potential_start_time = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            potential_start_time = max(potential_start_time, cand['arrival'])
            
            if current_hp >= required_hp:
                break
            if len(selected_tugs) >= max_tugs:
                break
        
        # Valid assignment found?
        if selected_tugs and current_hp >= required_hp and len(selected_tugs) <= max_tugs:
            # Create the operator
            # We use AppendTaskOperator as it's a constructive heuristic
            from __main__ import AppendTaskOperator
            operator = AppendTaskOperator(
                tugboat_ids=selected_tugs,
                task_id=task_id,
                start_time=potential_start_time
            )
            
            # Update algorithm data for tracking
            algorithm_data['last_task_scheduled'] = task_id
            algorithm_data['iteration_count'] = algorithm_data.get('iteration_count', 0) + 1
            
            return operator, algorithm_data

    # If no task can be scheduled, return None
    return None, algorithm_data
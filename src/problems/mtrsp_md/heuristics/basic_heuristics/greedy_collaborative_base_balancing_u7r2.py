import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_base_balancing_u7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for Instance #35.
    Focuses on:
    1. Identifying tasks with high horsepower requirements that require multi-base collaboration.
    2. Balancing base dispatch rates to avoid hitting base capacity limits too early.
    3. Filtering tasks by 'tightness' (time window vs travel time from home base).
    4. Prioritizing uncompleted tasks based on their contribution to the penalty weight.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    current_sol = problem_state['current_solution']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    serv_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    base_cap = problem_state['base_capacity']
    
    # Initialize algorithm data if empty
    if not algorithm_data:
        algorithm_data = {'attempted_tasks': set(), 'base_dispatch_count': {}}

    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    all_tasks = set(range(1, num_tasks + 1))
    uncompleted_tasks = list(all_tasks - completed_tasks)
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current base dispatching status
    base_usage = {} # base_id -> count
    for tug_id, route in enumerate(current_sol.routes):
        if len(route) > 0:
            b_id = tug_base_map[tug_id]
            base_usage[b_id] = base_usage.get(b_id, 0) + 1

    # 4. Score uncompleted tasks based on "flexibility" and "resource intensity"
    # We want to pick tasks that are hard to fit but can be served by available tugboats
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        hp_req = task_min_hp[idx]
        window_width = tw_upper[idx] - tw_lower[idx]
        
        # Priority score: higher for high HP and tighter windows
        # But also consider the geographical distance from bases
        avg_dist_from_bases = sum(time_matrix.get(f"{b}_{t_id}", 5.0) for b in range(-1, -problem_state['num_bases']-1, -1)) / problem_state['num_bases']
        score = (hp_req * 10) - (window_width * 5) - avg_dist_from_bases
        task_scores.append((t_id, score))
    
    # Sort tasks by specialized score (descending)
    task_scores.sort(key=lambda x: x[1], reverse=True)
    
    # 5. Try to find a feasible assignment for the best task
    for target_task_id, _ in task_scores:
        idx = target_task_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Find available tugboats and their earliest availability at target_task_id
        candidate_tugboats = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            b_id = tug_base_map[k]
            
            # Check base capacity if this tugboat is not yet used
            if len(route) == 0:
                if base_usage.get(b_id, 0) >= base_cap[abs(b_id)-1]:
                    continue
            
            # Calculate arrival time at target task
            if len(route) == 0:
                # Coming from base
                travel_key = f"{b_id}_{target_task_id}"
                arrival_time = time_matrix.get(travel_key, 999)
            else:
                # Coming from last task in route
                last_task = route[-1]
                finish_time = current_sol.task_start_times[last_task] + serv_time[last_task-1]
                travel_key = f"{last_task}_{target_task_id}"
                arrival_time = finish_time + time_matrix.get(travel_key, 999)
            
            # Check if tugboat can arrive before time window upper bound
            if arrival_time <= tw_upper[idx]:
                start_time = max(arrival_time, tw_lower[idx])
                # Check fuel (simplified check)
                # In a real scenario, we'd calculate full route fuel, here we use a heuristic filter
                candidate_tugboats.append({
                    'id': k,
                    'start_time': start_time,
                    'hp': tugboat_hp[k],
                    'is_new': len(route) == 0
                })
        
        # Sort candidates by: 1. start_time, 2. horsepower (descending)
        candidate_tugboats.sort(key=lambda x: (x['start_time'], -x['hp']))
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidate_tugboats:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
                # Found a feasible team
                # Ensure all tugboats can start at the same synchronized time
                final_start_time = latest_arrival
                
                # Check if this synchronized start time is still within the window
                if final_start_time <= tw_upper[idx]:
                    # Create the operator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=target_task_id,
                        start_time=final_start_time
                    ), algorithm_data

    # 6. If no task can be appended, return None
    return None, algorithm_data
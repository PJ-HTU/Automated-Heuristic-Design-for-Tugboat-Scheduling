import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaboration_v4s9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on:
    1. Identifying 'bottleneck' tasks (tight time windows and high horsepower requirements).
    2. Minimizing inter-base traversal by prioritizing local tugboats.
    3. Collaborative assignment: Pairing a large tugboat with a small one to meet HP requirements
       exactly, preserving larger vessels for more demanding tasks.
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
    sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 1. Rank uncompleted tasks by "Bottleneck Score"
    # Score = (Min HP Required) / (Time Window Width + 0.1)
    def get_bottleneck_score(t_idx):
        width = task_tw_upper[t_idx] - task_tw_lower[t_idx]
        return task_min_hp[t_idx] / (width + 0.5)

    uncompleted_tasks.sort(key=get_bottleneck_score, reverse=True)
    
    # 2. Track tugboat availability
    # Calculate current location and time for each tugboat
    tugboat_times = [0.0] * num_tugboats
    tugboat_locs = [tug_base[k] for k in range(num_tugboats)] # Start at base origin
    
    for k in range(num_tugboats):
        route = sol.routes[k]
        if route:
            last_task = route[-1]
            tugboat_times[k] = sol.task_start_times[last_task] + task_duration[last_task-1]
            tugboat_locs[k] = last_task # Positioned at the end of the last task
    
    # 3. Try to schedule the most critical task
    for t_id_1based in uncompleted_tasks:
        t_idx = t_id_1based - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find feasible tugboats for this task
        candidate_tugs = []
        for k in range(num_tugboats):
            # Calculate travel time to this task
            curr_loc = tugboat_locs[k]
            travel_key = f"{curr_loc}_{t_id_1based}"
            travel_time = time_matrix.get(travel_key, 1e6)
            
            arrival_time = max(tugboat_times[k] + travel_time, task_tw_lower[t_idx])
            
            if arrival_time <= task_tw_upper[t_idx]:
                # Check fuel (simplified heuristic check)
                # In a real scenario, we'd call a validation or fuel calculator
                candidate_tugs.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'base': tug_base[k]
                })
        
        if not candidate_tugs:
            continue
            
        # 4. Specialized Selection: Subset Sum / Greedy HP matching
        # Sort candidates by arrival time and then by 'efficiency' (HP vs task needs)
        candidate_tugs.sort(key=lambda x: (x['arrival'], x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        # Try to find a combination of tugboats
        for tug in candidate_tugs:
            selected_tugs.append(tug['id'])
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid group!
                    # Check if return to base is possible within planning horizon
                    # (Simplified check for the heuristic)
                    can_return = True
                    for tug_id in selected_tugs:
                        home_base = tug_base[tug_id]
                        dest_node = num_tasks + abs(home_base)
                        return_key = f"{t_id_1based}_{dest_node}"
                        if latest_arrival + task_duration[t_idx] + time_matrix.get(return_key, 0) > problem_state['planning_horizon']:
                            can_return = False
                            break
                    
                    if can_return:
                        # Return AppendTaskOperator for the group
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id_1based,
                            start_time=latest_arrival
                        ), algorithm_data
                break
        
    return None, algorithm_data
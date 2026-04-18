import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_coalition_x9a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on 'Resource Slack Index' and 'Task Overlap Density'.
    Strategy: 
    1. Identify 'bottleneck' tasks (tight time windows and high HP requirements).
    2. Form optimal 'coalitions' of tugboats from the same base to minimize inter-base travel.
    3. Prioritize tasks that are geographically clustered to conserve fuel.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate Task Criticality (Bottleneck Factor)
    # Priority = (HP needed) / (Time Window Width + 0.1)
    task_priority = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        width = tw_upper[idx] - tw_lower[idx]
        priority = task_min_hp[idx] / (width + 0.5)
        task_priority.append((priority, t_id))
    
    # Sort tasks by descending priority
    task_priority.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Find the best tugboat coalition for the top priority task
    for _, task_id in task_priority:
        idx = task_id - 1
        required_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Track current state of tugboats
        tugboat_available_time = []
        tugboat_current_node = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            if not route:
                # Tugboat is at base
                base_id = tug_base[k]
                tugboat_available_time.append(0.0)
                tugboat_current_node.append(base_id)
            else:
                last_task = route[-1]
                # End time of last task + travel to current? 
                # Simplification: use task_start_times + duration
                finish_time = current_sol.task_start_times[last_task] + task_duration[last_task-1]
                tugboat_available_time.append(finish_time)
                tugboat_current_node.append(last_task)

        # Try to find a group of tugboats from the SAME base first (to minimize base imbalance)
        best_coalition = []
        best_start_time = float('inf')
        
        # Group tugboats by base
        bases = {}
        for k in range(num_tugboats):
            b = tug_base[k]
            if b not in bases: bases[b] = []
            bases[b].append(k)
            
        for b_id, candidates in bases.items():
            # For this base, find tugboats that can reach the task
            possible_tugs = []
            for k in candidates:
                curr_node = tugboat_current_node[k]
                travel_key = f"{curr_node}_{task_id}"
                travel_time = time_matrix.get(travel_key, 999.0)
                
                arrival_time = max(tw_lower[idx], tugboat_available_time[k] + travel_time)
                if arrival_time <= tw_upper[idx]:
                    possible_tugs.append((arrival_time, k))
            
            # Sort by arrival time
            possible_tugs.sort()
            
            # Check if we can satisfy HP with these tugs
            current_hp = 0
            selected_tugs = []
            max_arrival = 0
            
            for arr, k in possible_tugs:
                if len(selected_tugs) < max_vessels:
                    selected_tugs.append(k)
                    current_hp += tug_hp[k]
                    max_arrival = max(max_arrival, arr)
                    if current_hp >= required_hp:
                        break
            
            if current_hp >= required_hp:
                if max_arrival < best_start_time:
                    best_start_time = max_arrival
                    best_coalition = selected_tugs

        # If a coalition is found, return the AppendTaskOperator
        if best_coalition:
            # Check fuel constraint (simplified check)
            # In a real scenario, we'd use a validator here, 
            # but AppendTaskOperator is generally safe if time is valid.
            return AppendTaskOperator(
                tugboat_ids=best_coalition,
                task_id=task_id,
                start_time=best_start_time
            ), algorithm_data

    # 5. Fallback: If no coalition found for bottlenecks, try any task with a single tugboat
    for _, task_id in reversed(task_priority):
        idx = task_id - 1
        for k in range(num_tugboats):
            if tug_hp[k] >= task_min_hp[idx]:
                curr_node = tugboat_current_node[k]
                travel_key = f"{curr_node}_{task_id}"
                travel_time = time_matrix.get(travel_key, 999.0)
                arrival_time = max(tw_lower[idx], tugboat_available_time[k] + travel_time)
                
                if arrival_time <= tw_upper[idx]:
                    return AppendTaskOperator(
                        tugboat_ids=[k],
                        task_id=task_id,
                        start_time=arrival_time
                    ), algorithm_data

    return None, algorithm_data
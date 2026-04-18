import random
import math
from typing import List, Dict, Union, Tuple

def collaborative_greedy_time_window_specialized_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Structure of Instance #35 Analysis:
    - High task density with overlapping time windows.
    - Multi-base constraints require careful selection of the 'nearest' base to minimize transit fuel.
    - Collaborative tasks (high H_s_min) are the primary bottleneck.
    
    Strategy:
    1. Identify uncompleted tasks and sort them by a 'Tightness-Power' index.
    2. Prioritize tasks with earlier deadlines and higher horsepower requirements.
    3. For each task, identify a 'Coalition' of tugboats from the same or nearby bases 
       that can reach the task within its time window while minimizing fuel consumption.
    4. Use the AppendTaskOperator to add the task to the routes of the coalition members.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [t for t in range(1, num_tasks + 1) if t not in completed_tasks]
    
    if not uncompleted:
        return None, algorithm_data

    # 2. Sort uncompleted tasks by a specialized priority index
    # Priority = Earliest Start Time + (1 / Window Slack) * weight
    def get_priority(task_idx):
        t_idx = task_idx - 1
        slack = max(0.1, task_tw_upper[t_idx] - task_tw_lower[t_idx])
        # Prioritize tasks that are hard to satisfy (high HP) and have tight windows
        return task_tw_lower[t_idx] - (task_min_hp[t_idx] / 5000.0) * slack

    uncompleted.sort(key=get_priority)

    # 3. Try to find a valid assignment for the highest priority task
    for task_id in uncompleted:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Find candidate tugboats and their earliest availability at this task
        candidates = []
        for k in range(num_tugboats):
            route = solution.routes[k]
            base_id = tugboat_base_map[k]
            
            # Determine last location and time
            if not route:
                last_node = base_id
                arrival_at_last = 0.0
            else:
                last_task = route[-1]
                last_node = last_task
                arrival_at_last = solution.task_start_times[last_task] + task_service_time[last_task-1]
            
            # Travel time from last node to current task
            travel_key = f"{last_node}_{task_id}"
            if travel_key in time_matrix:
                travel_time = time_matrix[travel_key]
                earliest_arrival = arrival_at_last + travel_time
                
                # Check if tugboat can reach task before window closes
                if earliest_arrival <= task_tw_upper[t_idx]:
                    # Calculate potential start time (cannot start before window opens)
                    actual_start = max(earliest_arrival, task_tw_lower[t_idx])
                    
                    # Heuristic cost: travel time + fuel penalty for high HP tugboats on low HP tasks
                    cost = travel_time * problem_state['tugboat_beta'][k] * tugboat_hp[k]
                    candidates.append({
                        'id': k,
                        'start_time': actual_start,
                        'hp': tugboat_hp[k],
                        'cost': cost
                    })
        
        # Sort candidates by earliest start time, then cost
        candidates.sort(key=lambda x: (x['start_time'], x['cost']))
        
        # Group candidates by start time to handle synchronization
        # (All tugboats in a collaborative task must start at the same time)
        best_coalition = []
        best_coalition_start = 0.0
        
        # Greedy approach: iterate through possible start times based on candidate arrivals
        for cand in candidates:
            potential_start = cand['start_time']
            coalition = []
            total_hp = 0.0
            
            for c in candidates:
                # If this tugboat can arrive by potential_start
                if c['start_time'] <= potential_start:
                    coalition.append(c['id'])
                    total_hp += c['hp']
                    
                if total_hp >= required_hp and len(coalition) <= max_vessels:
                    break
            
            if total_hp >= required_hp and len(coalition) <= max_vessels:
                best_coalition = coalition
                best_coalition_start = potential_start
                break
        
        if best_coalition:
            # We found a valid group of tugboats
            operator = AppendTaskOperator(
                tugboat_ids=best_coalition,
                task_id=task_id,
                start_time=best_coalition_start
            )
            return operator, algorithm_data

    # If no task can be appended, return None
    return None, algorithm_data
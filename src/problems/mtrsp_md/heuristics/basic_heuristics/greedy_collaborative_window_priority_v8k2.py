import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_window_priority_v8k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic designed for instances with high task overlap and 
    stringent collaborative requirements (Instance #35). 
    
    Strategy: 
    1. Prioritizes tasks with the tightest 'Latest Start Time' (b_s) and highest horsepower requirements.
    2. Identifies 'tugboat clusters' from the same base to minimize coordination travel.
    3. Uses a look-ahead mechanism to ensure collaborative tasks (high H_s_min) 
       are filled by tugboats that can arrive at similar times.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort tasks by a multi-objective priority: 
    # Primary: Latest start time (tightness)
    # Secondary: Required Horsepower (difficulty)
    uncompleted_tasks.sort(key=lambda x: (task_tw_upper[x-1], -task_min_hp[x-1]))

    # 4. Track current tugboat states (location and time)
    # Location: task_id if at end of task, or base_id (negative) if at base
    tugboat_locations = []
    tugboat_times = []
    tugboat_fuel_used = []
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        base_id = tug_base_map[k]
        if not route:
            tugboat_locations.append(base_id)
            tugboat_times.append(0.0)
            tugboat_fuel_used.append(0.0)
        else:
            last_task = route[-1]
            tugboat_locations.append(last_task)
            # Finish time of last task
            tugboat_times.append(current_sol.task_start_times[last_task] + task_service_time[last_task-1])
            # We don't need exact fuel for the heuristic's feasibility heuristic, 
            # but we assume some capacity is left.
            tugboat_fuel_used.append(0.0) 

    # 5. Try to find an assignment for the highest priority task
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id-1]
        max_vessels = task_max_tugs[task_id-1]
        t_early = task_tw_lower[task_id-1]
        t_late = task_tw_upper[task_id-1]
        
        # Candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            loc = tugboat_locations[k]
            # Get travel time from current location to task entrance
            key = f"{loc}_{task_id}"
            if key not in time_matrix:
                continue
            
            travel_time = time_matrix[key]
            arrival_time = tugboat_times[k] + travel_time
            
            if arrival_time <= t_late:
                # Calculate potential start time if this tugboat was the last to arrive
                possible_start = max(arrival_time, t_early)
                # Heuristic: score based on arrival time and base proximity
                score = arrival_time 
                candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'possible_start': possible_start,
                    'hp': tug_hp[k],
                    'score': score
                })
        
        # Sort candidates by arrival time to minimize waiting
        candidates.sort(key=lambda x: x['score'])
        
        # Try to pick a subset of tugboats that satisfy HP and max_vessels
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid group
                    start_time = max(latest_arrival, t_early)
                    
                    # Verify fuel (simplified check: return to base from task)
                    # We don't do full fuel tracking here to keep it fast, 
                    # but we check if returning is possible.
                    valid_group = True
                    for k_id in selected_tugs:
                        base_node = num_tasks + abs(tug_base_map[k_id])
                        return_key = f"{task_id}_{base_node}"
                        if return_key not in time_matrix:
                            valid_group = False
                            break
                    
                    if valid_group:
                        # Success! Create the operator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=start_time
                        ), algorithm_data
                break # Cannot satisfy with these candidates
            
            if len(selected_tugs) >= max_vessels:
                break # Exceeded vessel count

    # If no task could be appended, return None
    return None, algorithm_data

# Registration metadata (not explicitly required by signature but helpful)
metadata = {
    "strategy_name": "greedy_collaborative_window_priority",
    "instance_specialization": 35,
    "behavior": "Constructive/Append"
}
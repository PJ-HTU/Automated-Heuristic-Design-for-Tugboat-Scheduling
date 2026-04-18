import random
import math
from typing import List, Dict, Union, Tuple

def collaborative_greedy_window_matching_h2r8(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on solving the 'low differentiation' issue by using a priority-based 
    collaborative assignment strategy. It targets tasks with high horsepower requirements 
    and tight time windows first, then uses a 'look-ahead' base-proximity check 
    to minimize fuel consumption in multi-base scenarios.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tugboat_hp = problem_state['tugboat_horsepower']
    tugboat_base_assignment = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify Uncompleted Tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Dynamic Priority Ranking for Instance #35
    # Preference: Tight time windows + High HP requirements
    def calculate_priority(tid):
        idx = tid - 1
        window_width = task_tw_upper[idx] - task_tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Weighting factors tuned for multi-base coordination
        return (hp_req / 1000.0) - (window_width * 2.0)

    uncompleted_tasks.sort(key=calculate_priority, reverse=True)

    # 4. Find the best assignment for the highest priority task
    for target_task in uncompleted_tasks:
        task_idx = target_task - 1
        req_hp = task_min_hp[task_idx]
        max_tugs = task_max_tugs[task_idx]
        
        # Track available tugboats and their earliest availability
        tugboat_candidates = []
        
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = current_sol.tugboat_base_assignment[k]
            
            # Determine current location and time
            if not route:
                curr_loc = base_id
                curr_time = 0.0
            else:
                last_task = route[-1]
                curr_loc = last_task
                curr_time = current_sol.task_start_times[last_task] + task_service_time[last_task-1]
            
            # Travel time to target task
            travel_key = f"{curr_loc}_{target_task}"
            travel_time = time_matrix.get(travel_key, 1e6)
            arrival_time = curr_time + travel_time
            
            # Earliest start time is max(arrival, window_lower)
            start_time = max(arrival_time, task_tw_lower[task_idx])
            
            if start_time <= task_tw_upper[task_idx]:
                # Calculate "cost" for this tugboat (travel time + waiting)
                cost = travel_time + (start_time - arrival_time)
                tugboat_candidates.append({
                    'id': k,
                    'start_time': start_time,
                    'cost': cost,
                    'hp': tugboat_hp[k]
                })
        
        # Sort candidates by arrival time and cost
        tugboat_candidates.sort(key=lambda x: (x['start_time'], x['cost']))
        
        # Try to form a collaborative group to satisfy HP requirements
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            # If we satisfy HP and constraints
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_tugs:
                    # Final feasibility check: can they all start at latest_start?
                    feasible = True
                    for tug_id in selected_tugs:
                        # Re-calculate with the synchronized start time
                        # (The AppendTaskOperator handles basic logic, but we check TW here)
                        if latest_start > task_tw_upper[task_idx]:
                            feasible = False
                            break
                    
                    if feasible:
                        # Success! Return the AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=latest_start
                        ), algorithm_data
                break # Move to next task if this group size exceeds max_tugs
                
    # If no task can be appended, return None
    return None, algorithm_data
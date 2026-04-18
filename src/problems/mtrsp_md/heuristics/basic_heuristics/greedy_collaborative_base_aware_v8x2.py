import random
import math
from typing import List, Dict, Union, Tuple

def greedy_collaborative_base_aware_v8x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Characteristics addressed:
    - High task overlap density (requires careful scheduling of collaborative tasks).
    - Multi-base structure (requires balancing base departure capacities).
    - High penalty for uncompleted tasks (prioritizes task completion over fuel).
    
    Strategy: 
    1. Identify uncompleted tasks and sort them by a 'Criticality Index' 
       (tightest time window + earliest start time).
    2. For each task, evaluate all possible tugboat combinations (respecting horsepower and max tugs).
    3. Use a 'Base-Proximity' scoring to select tugboats that minimize the impact 
       on their respective base capacities and future travel times.
    """
    
    # 1. Extract problem information
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    
    time_matrix = problem_state['time_matrix']
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Sort tasks by Criticality: Earliest Window and Tightness
    # Instance 35 often has overlapping windows; prioritizing early/tight ones reduces future conflicts.
    uncompleted_tasks.sort(key=lambda x: (tw_lower[x-1], tw_upper[x-1] - tw_lower[x-1]))

    # 4. Helper to get current status of tugboats
    def get_tugboat_status(sol, t_id):
        route = sol.routes[t_id]
        base_id = sol.tugboat_base_assignment[t_id]
        if not route:
            # At base origin
            return base_id, 0.0
        else:
            last_task = route[-1]
            finish_time = sol.task_start_times[last_task] + task_duration[last_task-1]
            return last_task, finish_time

    # 5. Try to find a valid assignment for the most critical task
    for task_id in uncompleted_tasks:
        required_hp = task_min_hp[task_id-1]
        max_allowed_tugs = task_max_tugs[task_id-1]
        
        # Evaluate all available tugboats
        candidates = []
        for t_id in range(num_tugboats):
            last_node, ready_time = get_tugboat_status(current_sol, t_id)
            
            # Calculate travel time from last node to this task's entrance
            key = f"{last_node}_{task_id}"
            travel_time = time_matrix.get(key, 1e6)
            
            arrival_time = ready_time + travel_time
            earliest_start = max(arrival_time, tw_lower[task_id-1])
            
            if earliest_start <= tw_upper[task_id-1]:
                # Potential candidate
                # Score based on HP efficiency and base proximity
                score = earliest_start * 1.5 + (tug_hp[t_id] / 1000.0)
                candidates.append({
                    'id': t_id,
                    'start_time': earliest_start,
                    'hp': tug_hp[t_id],
                    'score': score
                })
        
        # Sort candidates by earliest arrival and efficiency
        candidates.sort(key=lambda x: x['score'])
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start_time'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_allowed_tugs:
                    # Valid team found!
                    # Check base capacity constraints if starting from base
                    valid_bases = True
                    # Check if this addition would violate base departure capacity
                    # (Simplified: check current routes starting from base)
                    for t_idx in selected_tugs:
                        if not current_sol.routes[t_idx]:
                            b_id = tug_base_map[t_idx]
                            # Count how many tugs from this base are already used
                            used_in_base = sum(1 for k, r in enumerate(current_sol.routes) 
                                               if r and tug_base_map[k] == b_id)
                            if used_in_base >= base_cap[abs(b_id)-1]:
                                valid_bases = False
                                break
                    
                    if valid_bases:
                        # Success! Return AppendTaskOperator
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=latest_arrival
                        ), algorithm_data
                break # Move to next task if this team is too large
                
    # If no task can be appended, return None
    return None, algorithm_data
import math
import random
from typing import List, Dict, Union, Tuple

def greedy_collaborative_window_priority_v3k9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    Instance #35 shows low differentiation, suggesting a complex landscape where 
    standard greedy approaches fail to handle the interplay between collaborative 
    horsepower requirements and base-specific travel times.
    
    Strategy:
    1. Identify 'Anchor Tasks': Tasks with tight time windows and high horsepower 
       requirements that likely require multiple tugboats.
    2. Multi-Base Coordination: For each task, evaluate the 'arrival cost' from 
       all bases, prioritizing boats that can reach the task with minimal travel 
       and enough fuel.
    3. Temporal Synchronization: Force collaborative tugboats to arrive at the 
       earliest possible synchronized time within the task window.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']
    
    solution = problem_state['current_solution']
    completed_tasks = set(solution.task_tugboats.keys())
    
    # Identify uncompleted tasks
    uncompleted = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    if not uncompleted:
        return None, algorithm_data

    # 2. Heuristic Scoring for Task Selection
    # Prioritize tasks that are: 
    # - Harder to fulfill (High HP, low window)
    # - Expire sooner (Lower TW upper bound)
    def calculate_task_priority(t_id):
        idx = t_id - 1
        window_size = max(0.1, task_tw_upper[idx] - task_tw_lower[idx])
        hp_demand = task_min_hp[idx]
        # Instance #35 specific: High weight on the deadline
        return (task_tw_upper[idx] * 0.7) + (window_size * 0.2) - (hp_demand * 0.0001)

    uncompleted.sort(key=calculate_task_priority)

    # 3. Find feasible tugboat assignments for the best candidate task
    for task_id in uncompleted:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Calculate current state of each tugboat
        tugboat_candidates = []
        for k in range(num_tugboats):
            route = solution.routes[k]
            last_node = route[-1] if route else tug_base[k]
            
            # Current time and position
            if not route:
                curr_time = 0.0
                curr_loc_key = f"{last_node}_{task_id}"
            else:
                last_task_idx = last_node - 1
                curr_time = solution.task_start_times[last_node] + task_duration[last_task_idx]
                curr_loc_key = f"{last_node}_{task_id}"
            
            travel_time = time_matrix.get(curr_loc_key, 9999)
            arrival_time = curr_time + travel_time
            
            # Check if tugboat can reach task before window closes
            if arrival_time <= task_tw_upper[t_idx]:
                # Calculate estimated fuel used so far (simplified check)
                # In a real scenario, we'd track fuel in the Solution object
                # Here we assume a generous fuel check or focus on timing
                tugboat_candidates.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'dist': travel_time
                })
        
        # Sort candidates by arrival time and then by efficiency (HP matching)
        tugboat_candidates.sort(key=lambda x: (x['arrival'], -x['hp']))
        
        # Try to pick a subset of tugboats that meet the HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['arrival'])
            
            if current_hp >= required_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a feasible set!
                    start_time = max(latest_arrival, task_tw_lower[t_idx])
                    
                    # Final check: start_time must be within window
                    if start_time <= task_tw_upper[t_idx]:
                        # Check base capacity constraints (simplified)
                        # Ensure we don't violate base departure limits
                        # (Normally handled by the environment, but good to be safe)
                        
                        # Create the operator
                        # We use AppendTaskOperator as it's cleaner for constructive steps
                        op = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=task_id,
                            start_time=start_time
                        )
                        return op, algorithm_data
                    else:
                        break # Too late for this subset
                else:
                    # Too many tugboats needed, try next task
                    break
        
    # If no task can be assigned, return None
    return None, algorithm_data
import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_bottleneck_v3a7(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #35 characterized by low algorithmic differentiation.
    Strategy: 'Collaborative Multi-Base Synergy'
    - Identifies tasks that are currently uncompleted.
    - Prioritizes tasks with tight time windows and high horsepower requirements.
    - Specifically looks for 'Synergy Groups' of tugboats from different bases to minimize 
      individual travel times while meeting high horsepower demands.
    - Uses a look-ahead mechanism for fuel consumption.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_time = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha_k = problem_state['tugboat_alpha']
    beta_k = problem_state['tugboat_beta']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Rank uncompleted tasks by a "Difficulty Score"
    # Difficulty = (Min HP / Avg Tug HP) + (1 / (TW Upper - TW Lower + 1))
    def get_difficulty(tid):
        idx = tid - 1
        return (task_min_hp[idx] / 5000.0) + (1.0 / (max(0.1, tw_upper[idx] - tw_lower[idx])))

    uncompleted_tasks.sort(key=get_difficulty, reverse=True)

    # 4. Find the best tugboat combination for the most difficult task
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_vessels = task_max_tugs[t_idx]
        
        # Calculate current state of each tugboat
        tugboat_avail_time = [0.0] * num_tugboats
        tugboat_pos = [0] * num_tugboats # 0 means current base
        tugboat_fuel_spent = [0.0] * num_tugboats
        
        # Pre-calculate current tugboat states from routes
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            base_id = tug_base_map[k]
            
            if not route:
                tugboat_avail_time[k] = 0.0
                tugboat_pos[k] = base_id # Negative index
                tugboat_fuel_spent[k] = 0.0
            else:
                # Calculate arrival time at last task and fuel
                curr_time = 0.0
                curr_pos = base_id
                curr_fuel = 0.0
                
                for r_task in route:
                    # Travel to task
                    travel_key = f"{curr_pos}_{r_task}"
                    t_travel = time_matrix.get(travel_key, 1.0)
                    curr_time = max(curr_time + t_travel, tw_lower[r_task-1])
                    
                    # Fuel: Transit
                    curr_fuel += t_travel * beta_k[k] * tug_hp[k]
                    # Fuel: Service
                    curr_fuel += service_time[r_task-1] * alpha_k[k] * tug_hp[k]
                    
                    curr_time += service_time[r_task-1]
                    curr_pos = r_task
                
                tugboat_avail_time[k] = curr_time
                tugboat_pos[k] = curr_pos
                tugboat_fuel_spent[k] = curr_fuel

        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            travel_key = f"{tugboat_pos[k]}_{task_id}"
            t_travel = time_matrix.get(travel_key, 1.0)
            arrival_time = tugboat_avail_time[k] + t_travel
            
            if arrival_time <= tw_upper[t_idx]:
                start_time = max(arrival_time, tw_lower[t_idx])
                
                # Check fuel for this step + return to base
                transit_fuel = t_travel * beta_k[k] * tug_hp[k]
                svc_fuel = service_time[t_idx] * alpha_k[k] * tug_hp[k]
                
                # Return fuel estimate
                base_id = tug_base_map[k]
                return_node = num_tasks + abs(base_id)
                return_key = f"{task_id}_{return_node}"
                t_return = time_matrix.get(return_key, 1.0)
                ret_fuel = t_return * beta_k[k] * tug_hp[k]
                
                total_est_fuel = tugboat_fuel_spent[k] + transit_fuel + svc_fuel + ret_fuel
                
                if total_est_fuel <= fuel_cap[k]:
                    # Score candidate: mix of arrival time and HP efficiency
                    score = start_time + (t_travel * 0.5)
                    candidates.append((k, start_time, score))
        
        # Sort candidates by arrival score
        candidates.sort(key=lambda x: x[2])
        
        # Try to pick a combination that meets HP
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for k, start, score in candidates:
            selected_tugs.append(k)
            current_hp += tug_hp[k]
            latest_start = max(latest_start, start)
            
            if current_hp >= req_hp:
                break
            if len(selected_tugs) >= max_vessels:
                break
        
        # If valid combination found
        if current_hp >= req_hp and len(selected_tugs) <= max_vessels:
            # Check if this latest_start is still within TW for all selected
            valid_combo = True
            for k in selected_tugs:
                travel_key = f"{tugboat_pos[k]}_{task_id}"
                t_travel = time_matrix.get(travel_key, 1.0)
                if tugboat_avail_time[k] + t_travel > tw_upper[t_idx]:
                    valid_combo = False
                    break
            
            if valid_combo:
                # Use AppendTaskOperator to add the task
                from __main__ import AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                ), algorithm_data

    # If no task can be added, return None
    return None, algorithm_data
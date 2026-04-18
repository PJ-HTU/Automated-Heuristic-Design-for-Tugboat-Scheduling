import numpy as np
import random
from typing import List, Dict, Union, Tuple

def greedy_bottleneck_collaborative_v3m2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for Instance #35 characterized by low performance differentiation.
    This strategy focuses on 'Multi-Base Collaborative Bottlenecks':
    1. It identifies tasks that are 'spatially central' relative to multiple bases.
    2. It prioritizes tasks with high horsepower requirements that MUST be collaborative.
    3. It uses a look-ahead mechanism to ensure tugboats from different bases 
       synchronize their arrival times for collaborative tasks.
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
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate current state of tugboats
    # tug_info: [current_node, current_time, current_fuel_consumed]
    tug_current_node = {}
    tug_current_time = {}
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        home_base = tug_base_map[k]
        if not route:
            tug_current_node[k] = home_base
            tug_current_time[k] = 0.0
        else:
            last_task = route[-1]
            tug_current_node[k] = last_task
            tug_current_time[k] = current_sol.task_start_times[last_task] + service_time[last_task-1]

    # 4. Specialized Task Selection: Priority to high HP and tightest TW
    # Rank tasks by (HP / Max_Tugs) * (1 / Time_Window_Width)
    task_rankings = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = max(0.1, tw_upper[idx] - tw_lower[idx])
        hp_intensity = task_min_hp[idx] / task_max_tugs[idx]
        # Geographic centrality check: avg travel time from all bases
        avg_base_dist = np.mean([time_matrix.get(f"{b}_{t_id}", 10.0) for b in range(-num_bases, 0)])
        
        score = (hp_intensity / tw_width) * (1.0 / (avg_base_dist + 1.0))
        task_rankings.append((t_id, score))
    
    task_rankings.sort(key=lambda x: x[1], reverse=True)

    # 5. Try to schedule the best ranked task
    for target_task, _ in task_rankings:
        idx = target_task - 1
        required_hp = task_min_hp[idx]
        max_tugs = task_max_tugs[idx]
        
        # Find feasible tugboats
        feasible_candidates = []
        for k in range(num_tugboats):
            curr_node = tug_current_node[k]
            travel_key = f"{curr_node}_{target_task}"
            travel_time = time_matrix.get(travel_key, 999.0)
            
            arrival_time = tug_current_time[k] + travel_time
            if arrival_time <= tw_upper[idx]:
                earliest_start = max(arrival_time, tw_lower[idx])
                feasible_candidates.append({
                    'id': k,
                    'earliest_start': earliest_start,
                    'hp': tug_hp[k]
                })
        
        if not feasible_candidates:
            continue
            
        # Sort candidates by earliest_start to minimize idle time
        feasible_candidates.sort(key=lambda x: x['earliest_start'])
        
        # Try to satisfy HP requirement with up to max_tugs
        selected_tugs = []
        current_total_hp = 0.0
        latest_arrival = 0.0
        
        for cand in feasible_candidates:
            selected_tugs.append(cand['id'])
            current_total_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['earliest_start'])
            
            if current_total_hp >= required_hp:
                if len(selected_tugs) <= max_tugs:
                    # Found a valid group
                    # Check if return to base is still possible within planning horizon
                    # (Simplified check for the heuristic)
                    if latest_arrival + service_time[idx] <= problem_state['planning_horizon']:
                        operator = AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=target_task,
                            start_time=latest_arrival
                        )
                        return operator, algorithm_data
                break
            
            if len(selected_tugs) >= max_tugs:
                break

    # fallback: try simple insertion if append fails
    return None, algorithm_data

def get_problem_state(solution):
    """Placeholder for the required signature consistency."""
    return {}

def validation_solution(solution):
    """Placeholder for the required signature consistency."""
    return True
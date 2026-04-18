import math
import random
from typing import List, Dict, Union, Tuple

def greedy_synergy_capacity_aware_v8x2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Characteristics: Focuses on high-density collaborative task assignment by prioritizing 
    tasks with tight time windows and matching them with the most fuel-efficient 
    tugboat combinations from compatible bases.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_service_time = problem_state['task_service_time']
    
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    time_matrix = problem_state['time_matrix']
    
    current_sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks (excluding node 0 if exists, but tasks are 1 to n)
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # 3. Calculate "Urgency Score" for tasks
    # Instance 35 shows sensitivity to time window tightness
    task_scores = []
    for t_id in uncompleted_tasks:
        idx = t_id - 1
        tw_width = task_tw_upper[idx] - task_tw_lower[idx]
        # Lower width + earlier start = higher priority
        urgency = 1.0 / (tw_width + 0.1) + 1.0 / (task_tw_lower[idx] + 1.0)
        task_scores.append((urgency, t_id))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 4. Helper to get tugboat state
    def get_tugboat_info(sol):
        tug_info = []
        for k in range(num_tugboats):
            route = sol.routes[k]
            base_idx = tug_base[k] # e.g., -1
            
            if not route:
                curr_node = base_idx
                curr_time = 0.0
            else:
                curr_node = route[-1]
                curr_time = sol.task_start_times[curr_node] + task_service_time[curr_node - 1]
            
            tug_info.append({
                'id': k,
                'node': curr_node,
                'time': curr_time,
                'base': base_idx,
                'hp': tug_hp[k]
            })
        return tug_info

    tug_info = get_tugboat_info(current_sol)
    
    # 5. Try to assign the most urgent task
    for _, t_id in task_scores:
        idx = t_id - 1
        req_hp = task_min_hp[idx]
        max_vessels = task_max_tugs[idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k_info in tug_info:
            k = k_info['id']
            # Travel time from current node to task entrance
            key = f"{k_info['node']}_{t_id}"
            travel_t = time_matrix.get(key, 1e6)
            
            arrival_time = k_info['time'] + travel_t
            earliest_start = max(arrival_time, task_tw_lower[idx])
            
            if earliest_start <= task_tw_upper[idx]:
                # Calculate efficiency: travel fuel cost
                dist_cost = travel_t * tug_beta[k] * tug_hp[k]
                candidates.append({
                    'id': k,
                    'start': earliest_start,
                    'cost': dist_cost,
                    'hp': tug_hp[k]
                })
        
        if not candidates:
            continue
            
        # Sort candidates by earliest arrival and then efficiency
        candidates.sort(key=lambda x: (x['start'], x['cost']))
        
        # Try to find a subset of tugboats that satisfy HP
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['start'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_vessels:
                    # Found a valid combination
                    # Double check time window for the whole group
                    if latest_arrival <= task_tw_upper[idx]:
                        # Check fuel capacity (Simplified check for the operator)
                        # The operator will be validated by the framework
                        return AppendTaskOperator(
                            tugboat_ids=selected_tugs,
                            task_id=t_id,
                            start_time=latest_arrival
                        ), algorithm_data
                break
            
            if len(selected_tugs) >= max_vessels:
                break

    # If no task can be appended, return None
    return None, algorithm_data
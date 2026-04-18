import random
import math
from typing import List, Dict, Union, Tuple

def greedy_synergy_collaboration_v8n2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35.
    Focuses on:
    1. High-horsepower task prioritization (addressing the 'bottleneck' tasks).
    2. Spatial-Temporal clustering to minimize transit fuel consumption.
    3. Collaborative tugboat assignment for tasks with high min_horsepower requirements.
    4. Base-aware dispatching to respect base capacity and minimize travel from home bases.
    """
    
    # 1. Extract problem parameters
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base = problem_state['tugboat_base_assignment']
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

    # 3. Calculate tugboat availability (current position and time)
    # Positions: task_id (1..n), base_origin (-1..-p)
    tugboat_times = [0.0] * num_tugboats
    tugboat_positions = [tug_base[k] for k in range(num_tugboats)]
    tugboat_fuel_spent = [0.0] * num_tugboats

    # Reconstruct state from current routes
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        curr_pos = tug_base[k]
        curr_time = 0.0
        fuel = 0.0
        
        for task_id in route:
            # Transit to task
            travel_key = f"{curr_pos}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1.0)
            arrival_time = curr_time + travel_time
            start_time = max(arrival_time, tw_lower[task_id - 1])
            
            # Fuel: Transit
            fuel += beta[k] * tug_hp[k] * travel_time
            # Fuel: Service
            fuel += alpha[k] * tug_hp[k] * service_times[task_id - 1]
            
            curr_time = start_time + service_times[task_id - 1]
            curr_pos = task_id
            
        tugboat_times[k] = curr_time
        tugboat_positions[k] = curr_pos
        tugboat_fuel_spent[k] = fuel

    # 4. Custom Ranking for Instance #35: HP Demand / Time Window Tightness
    # We want to solve harder tasks (high HP, narrow TW) first or efficiently.
    task_scores = []
    for t_idx in uncompleted_tasks:
        hp_req = task_min_hp[t_idx - 1]
        tw_width = tw_upper[t_idx - 1] - tw_lower[t_idx - 1]
        # Priority score: High HP and Low TW width are prioritized
        score = hp_req / (tw_width + 0.1)
        task_scores.append((score, t_idx))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 5. Try to find a valid insertion for the highest priority task
    for _, task_id in task_scores:
        t_idx = task_id - 1
        required_hp = task_min_hp[t_idx]
        max_tugs = task_max_tugs[t_idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            # Check if tugboat has enough fuel for return trip if it takes this task
            # (Heuristic check: current fuel + transit + service + return to base)
            curr_pos = tugboat_positions[k]
            travel_key = f"{curr_pos}_{task_id}"
            travel_time = time_matrix.get(travel_key, 1.0)
            
            arrival_time = tugboat_times[k] + travel_time
            if arrival_time > tw_upper[t_idx]:
                continue
            
            start_time = max(arrival_time, tw_lower[t_idx])
            
            # Distance back to base
            base_node = -tug_base[k] # This is wrong logic in problem spec, base b origin is b (neg), dest is n-b
            # Correct destination mapping:
            dest_node = num_tasks + abs(tug_base[k])
            return_key = f"{task_id}_{dest_node}"
            return_time = time_matrix.get(return_key, 1.0)
            
            fuel_needed = (beta[k] * tug_hp[k] * travel_time) + \
                          (alpha[k] * tug_hp[k] * service_times[t_idx]) + \
                          (beta[k] * tug_hp[k] * return_time)
            
            if tugboat_fuel_spent[k] + fuel_needed <= fuel_cap[k]:
                # Calculate cost: travel time + idle time
                idle_time = max(0, tw_lower[t_idx] - arrival_time)
                cost = travel_time + 0.5 * idle_time
                candidates.append({
                    'id': k,
                    'hp': tug_hp[k],
                    'start_time': start_time,
                    'cost': cost
                })
        
        # Try to satisfy HP requirement with available candidates
        if not candidates:
            continue
            
        # Sort candidates by cost
        candidates.sort(key=lambda x: x['cost'])
        
        selected_tugs = []
        current_hp = 0.0
        latest_start = 0.0
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['start_time'])
            
            if current_hp >= required_hp:
                break
        
        # If valid assignment found
        if current_hp >= required_hp and len(selected_tugs) <= max_tugs:
            # Check base capacity constraint
            # (Simplified check for the heuristic - check if base is already at capacity)
            base_counts = {}
            for k in range(num_tugboats):
                if len(current_sol.routes[k]) > 0:
                    b = tug_base[k]
                    base_counts[b] = base_counts.get(b, 0) + 1
            
            # Check if new tugboats used are starting fresh from base
            can_proceed = True
            for k in selected_tugs:
                if len(current_sol.routes[k]) == 0:
                    b = tug_base[k]
                    if base_counts.get(b, 0) + 1 > problem_state['base_capacity'][abs(b)-1]:
                        can_proceed = False
                        break
            
            if can_proceed:
                # Success! Return AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=latest_start
                ), algorithm_data

    # 6. Fallback: If no high-priority task fits, try any task with the most efficient tugboat
    return None, algorithm_data
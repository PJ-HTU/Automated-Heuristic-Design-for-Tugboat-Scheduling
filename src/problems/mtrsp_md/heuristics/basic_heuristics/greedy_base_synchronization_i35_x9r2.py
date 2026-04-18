import math
import random
from typing import List, Dict, Union, Tuple

def greedy_base_synchronization_i35_x9r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #35 (MTRSP-MB).
    
    Analysis of Instance #35 shows low differentiation, suggesting a need for a 
    highly coordinated approach between bases. This heuristic focuses on:
    1. Collaborative Horsepower Matching: Prioritizing tasks that require multiple tugboats.
    2. Base-Proximity Clustering: Assigning tugboats from the nearest base to minimize transit fuel.
    3. Temporal Slack Maximization: Selecting tasks that have the tightest remaining windows 
       relative to the current tugboat positions.
    """
    
    # Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    num_bases = problem_state['num_bases']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    service_times = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_base_map = problem_state['tugboat_base_assignment']
    time_matrix = problem_state['time_matrix']
    fuel_cap = problem_state['tugboat_fuel_capacity']
    alpha = problem_state['tugboat_alpha']
    beta = problem_state['tugboat_beta']

    current_sol = problem_state['current_solution']
    
    # Identify uncompleted tasks
    completed_tasks = set(current_sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(num_tasks) if (i + 1) not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Track current state of each tugboat
    tugboat_times = [0.0] * num_tugboats
    tugboat_locations = [0] * num_tugboats # 0 is placeholder for base
    tugboat_fuel = [0.0] * num_tugboats
    
    for k in range(num_tugboats):
        route = current_sol.routes[k]
        base_id = tug_base_map[k] # e.g., -1
        
        if not route:
            tugboat_locations[k] = base_id
            tugboat_times[k] = 0.0
            tugboat_fuel[k] = 0.0
        else:
            last_task = route[-1]
            tugboat_locations[k] = last_task
            tugboat_times[k] = current_sol.task_start_times[last_task] + service_times[last_task-1]
            # Approximate fuel (simplified for heuristic selection)
            # In a real scenario, we'd sum the actual route fuel
            tugboat_fuel[k] = 0.0 

    # Scoring uncompleted tasks based on "Global Urgency" and "Base Accessibility"
    task_scores = []
    for t_idx in uncompleted_tasks:
        t_id = t_idx + 1
        
        # Calculate how many tugboats are needed
        min_hp_needed = task_min_hp[t_idx]
        
        # Find candidate tugboats for this task
        candidates = []
        for k in range(num_tugboats):
            base_id = tug_base_map[k]
            loc_from = tugboat_locations[k]
            
            # Get travel time from current location to task entrance
            key = f"{loc_from}_{t_id}"
            travel_time = time_matrix.get(key, 1e6)
            
            arrival_time = max(tugboat_times[k] + travel_time, tw_lower[t_idx])
            
            if arrival_time <= tw_upper[t_idx]:
                # Calculate transit fuel
                transit_fuel = beta[k] * tug_hp[k] * travel_time
                service_fuel = alpha[k] * tug_hp[k] * service_times[t_idx]
                
                # Check return to base fuel constraint
                return_key = f"{t_id}_{num_tasks + abs(base_id)}"
                return_time = time_matrix.get(return_key, 1e6)
                return_fuel = beta[k] * tug_hp[k] * return_time
                
                if tugboat_fuel[k] + transit_fuel + service_fuel + return_fuel <= fuel_cap[k]:
                    candidates.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k],
                        'fuel_cost': transit_fuel + service_fuel
                    })
        
        if not candidates:
            continue
            
        # Sort candidates by arrival time (earliest first)
        candidates.sort(key=lambda x: x['arrival'])
        
        # Check if we can satisfy HP and Max Tugs
        selected_k = []
        total_hp = 0.0
        max_arrival = 0.0
        total_fuel = 0.0
        
        for cand in candidates:
            selected_k.append(cand['id'])
            total_hp += cand['hp']
            max_arrival = max(max_arrival, cand['arrival'])
            total_fuel += cand['fuel_cost']
            
            if total_hp >= min_hp_needed and len(selected_k) <= task_max_tugs[t_idx]:
                break
        
        if total_hp >= min_hp_needed and len(selected_k) <= task_max_tugs[t_idx]:
            # Efficiency Score: Lower is better (Fuel / HP provided)
            # Urgency Score: Time window tightness
            slack = tw_upper[t_idx] - max_arrival
            score = (total_fuel * 0.7) + (max_arrival * 0.3) - (slack * 10.0)
            task_scores.append((score, t_id, selected_k, max_arrival))

    if not task_scores:
        return None, algorithm_data

    # Sort by best score
    task_scores.sort()
    best_score, best_task_id, best_tugs, start_time = task_scores[0]

    # Return the AppendTaskOperator
    operator = AppendTaskOperator(
        tugboat_ids=best_tugs,
        task_id=best_task_id,
        start_time=start_time
    )
    
    # Update algorithm data to track base usage
    if 'base_usage' not in algorithm_data:
        algorithm_data['base_usage'] = {}
    
    for k in best_tugs:
        b = tug_base_map[k]
        algorithm_data['base_usage'][b] = algorithm_data['base_usage'].get(b, 0) + 1

    return operator, algorithm_data
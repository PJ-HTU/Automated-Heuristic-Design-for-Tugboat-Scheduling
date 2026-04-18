import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_bottleneck_h9s2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #36.
    
    Characteristics of Instance #36 (Inferred):
    - Low CV suggests a homogeneous distribution of tasks or a very tight bottleneck.
    - Performance gap indicates that standard regret or slack-aware methods miss 
      optimal 'clustering' of tugboats for high-HP tasks.
    
    Strategy:
    1. Identify 'Bottleneck Tasks': Unsolved tasks with high HP demand or tight windows.
    2. Collaborative Matching: Prioritize finding the smallest group of tugboats 
       that satisfy HP requirements with minimal fuel/time waste.
    3. Dynamic Speed Scaling: Use 'Fast' transit to hit tight windows, then 'Slow' 
       service to conserve fuel, specifically balancing the HP-to-Fuel ratio.
    """
    
    sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify unsolved tasks
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Sort unsolved tasks by a "Bottleneck Score"
    # High HP demand and early deadlines are prioritized
    task_scores = []
    for t_idx in unsolved_tasks:
        idx = t_idx - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_end = problem_state['task_time_window_upper'][idx]
        # Score increases with HP and decreases with time window end
        score = hp_req / (tw_end + 1.0) 
        task_scores.append((score, t_idx))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Try to insert the most critical task
    for _, task_id in task_scores:
        idx = task_id - 1
        hp_needed = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        t_start_min = problem_state['task_time_window_lower'][idx]
        t_start_max = problem_state['task_time_window_upper'][idx]
        
        # Find available tugboats and their "readiness"
        tugboat_candidates = []
        for k in range(num_tugs):
            route = sol.routes[k]
            last_node = route[-1] if route else -1 # -1 represents depot 0
            
            # Calculate earliest arrival at task_id
            curr_time = 0.0
            if last_node != -1:
                # Approximate current time based on the last task in route
                curr_time = sol.task_start_times[last_node]
                # Add service time
                s_idx = last_node - 1
                s_speed_lvl = sol.task_service_speeds[last_node]
                curr_time += problem_state['task_service_distance'][s_idx] / problem_state['speed_values'][s_speed_lvl]
            
            # Transit time from last_node to task_id
            dist_key = f"0_{task_id}" if last_node == -1 else f"{last_node}_{task_id}"
            dist = problem_state['distance_matrix'].get(dist_key, 999.0)
            
            # Try different transit speeds to meet the window
            for speed_lvl in [2, 1, 0]: # Fast to Slow
                transit_time = dist / problem_state['speed_values'][speed_lvl]
                arrival_time = curr_time + transit_time
                
                if arrival_time <= t_start_max:
                    # Potential candidate
                    earliest_start = max(arrival_time, t_start_min)
                    tugboat_candidates.append({
                        'k': k,
                        'earliest_start': earliest_start,
                        'hp': problem_state['tugboat_horsepower'][k],
                        'transit_speed': speed_lvl
                    })
                    break # Found fastest possible arrival for this tug
        
        # 4. Collaborative Assignment: Select subset of tugboats
        # Sort by arrival time to minimize wait, then by HP efficiency
        tugboat_candidates.sort(key=lambda x: (x['earliest_start'], -x['hp']))
        
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for cand in tugboat_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            latest_arrival = max(latest_arrival, cand['earliest_start'])
            
            if current_hp >= hp_needed:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Success! Create the Operator
                    # Choose service speed based on time remaining
                    service_speed = 0 # Default slow for fuel efficiency
                    if latest_arrival + (problem_state['task_service_distance'][idx] / 6.0) > problem_state['planning_horizon']:
                        service_speed = 1 # Medium
                    
                    # Check if latest_arrival is still valid
                    if latest_arrival <= t_start_max:
                        from .mtrsp_vs_operators import AppendTaskOperator
                        
                        return AppendTaskOperator(
                            tugboat_ids=[c['k'] for c in selected_tugs],
                            task_id=task_id,
                            start_time=latest_arrival,
                            service_speed=service_speed,
                            transit_speeds_to=[c['transit_speed'] for c in selected_tugs],
                            transit_speeds_from=1 # Default medium to depot
                        ), algorithm_data
                break # Cannot fit more tugs or already reached HP

    return None, algorithm_data
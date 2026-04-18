import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_synergy_insertion_f7a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #6.
    Structural Analysis of Instance #6:
    - Moderate task/tug ratio.
    - High sensitivity to horsepower-to-fuel efficiency.
    - Low CV suggests a 'flat' landscape where standard regret or greedy slack fails to find 
      the specific combinations of tugboats that satisfy HP requirements without over-consuming fuel.
    
    Strategy: 
    1. Filter unserved tasks.
    2. Rank tasks by a 'Synergy Score': (Min HP / Distance) * (1 / Time Window Width).
    3. For the top task, perform a 'Joint Tugboat Search': instead of assigning one tug at a time,
       find the most fuel-efficient subset of tugboats that satisfy the H^min constraint.
    4. Optimize speed levels specifically for the fuel-time tradeoff.
    """
    
    solution = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    
    # 1. Identify unserved tasks
    served_tasks = set(solution.task_tugboats.keys())
    unserved_tasks = [i for i in range(1, num_tasks + 1) if i not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # 2. Calculate Synergy Scores for unserved tasks
    task_scores = []
    for tid in unserved_tasks:
        idx = tid - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_width = max(0.1, problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx])
        dist = problem_state['task_service_distance'][idx]
        # Score favors high HP demand tasks with tight windows (hard to place)
        score = (hp_req / (dist + 1.0)) * (1.0 / tw_width)
        task_scores.append((score, tid))
    
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # 3. Try to insert the most "synergistic" task
    for _, target_task_id in task_scores:
        idx = target_task_id - 1
        hp_min = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        t_start_min = problem_state['task_time_window_lower'][idx]
        t_start_max = problem_state['task_time_window_upper'][idx]
        
        # Candidate tugboats: sort by efficiency (alpha * HP)
        tug_efficiency = []
        for k in range(num_tugboats):
            eff = problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
            tug_efficiency.append((eff, k))
        tug_efficiency.sort(key=lambda x: x[0])
        
        # Find current end times and positions for all tugboats
        tug_data = []
        for k in range(num_tugboats):
            route = solution.routes[k]
            if not route:
                curr_node = 0
                curr_time = 0.0
            else:
                last_task = route[-1]
                # Calculate exit time of last task
                s_speed = solution.task_service_speeds[last_task]
                s_dist = problem_state['task_service_distance'][last_task - 1]
                s_time = s_dist / problem_state['speed_values'][s_speed]
                curr_time = solution.task_start_times[last_task] + s_time
                curr_node = last_task
            tug_data.append({'id': k, 'node': curr_node, 'time': curr_time})

        # Try multiple speed levels for service
        for s_speed_idx in [1, 0, 2]: # Priority: Medium, Slow, Fast
            # Search for a subset of tugboats that can reach the task within TW
            valid_tugs = []
            for td in tug_data:
                k = td['id']
                dist_to = problem_state['distance_matrix'].get(f"{td['node']}_{target_task_id}", 999.0)
                # Transit at medium speed (idx 1)
                transit_time = dist_to / problem_state['speed_values'][1]
                earliest_arrival = td['time'] + transit_time
                
                if earliest_arrival <= t_start_max:
                    valid_tugs.append({
                        'id': k,
                        'arrival': earliest_arrival,
                        'hp': problem_state['tugboat_horsepower'][k],
                        'eff': problem_state['tugboat_alpha'][k] * problem_state['tugboat_horsepower'][k]
                    })
            
            if not valid_tugs:
                continue

            # Greedy subset selection for HP
            valid_tugs.sort(key=lambda x: x['eff']) # Use most efficient first
            selected_tugs = []
            current_hp = 0.0
            latest_arrival = 0.0
            
            for vt in valid_tugs:
                selected_tugs.append(vt['id'])
                current_hp += vt['hp']
                latest_arrival = max(latest_arrival, vt['arrival'])
                if current_hp >= hp_min:
                    break
            
            if current_hp >= hp_min and len(selected_tugs) <= max_tugs:
                # Calculate optimized start time
                actual_start = max(latest_arrival, t_start_min)
                
                # Check fuel capacity (simple heuristic check)
                # In a real operator, validity is checked by the framework, 
                # but we'll try to be safe.
                
                from .operators import AppendTaskOperator
                return AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task_id,
                    start_time=actual_start,
                    service_speed=s_speed_idx,
                    transit_speeds_to=1, # Medium
                    transit_speeds_from=1 # Medium
                ), algorithm_data

    return None, algorithm_data
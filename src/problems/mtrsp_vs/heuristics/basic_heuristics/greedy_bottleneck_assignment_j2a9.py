import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_bottleneck_assignment_j2a9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    Focuses on 'Bottleneck HP-Time Density' - prioritizing tasks that are hardest to satisfy 
    due to high horsepower requirements relative to their time window flexibility.
    
    Strategy:
    1. Calculate a 'Difficulty Score' for each unserved task based on HP requirements, 
       time window tightness, and distance from the depot.
    2. Iteratively pick the most difficult task.
    3. Find the 'Best Fit' tugboat group: the set of tugboats that meets HP requirements 
       with minimum fuel consumption and minimum time window consumption.
    4. Dynamically adjust speeds (transit and service) to ensure feasibility.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unserved tasks
    served_tasks = set(current_sol.task_start_times.keys())
    unserved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in served_tasks]
    
    if not unserved_tasks:
        return None, algorithm_data

    # Calculate task difficulty scores
    task_scores = []
    for tid in unserved_tasks:
        idx = tid - 1
        hp_req = problem_state['task_min_horsepower'][idx]
        tw_width = max(0.5, problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx])
        dist_depot = problem_state['distance_matrix'].get(f'0_{tid}', 10.0)
        
        # Difficulty = (HP Demand / Time Window) * Distance Penalty
        # High HP and narrow windows are prioritized
        score = (hp_req / tw_width) * (1 + dist_depot / 20.0)
        task_scores.append((score, tid))
    
    # Sort tasks by difficulty descending
    task_scores.sort(key=lambda x: x[0], reverse=True)
    
    # Speed constants
    speeds = problem_state['speed_values'] # [6, 10, 15]
    
    for _, target_task in task_scores:
        idx = target_task - 1
        hp_needed = problem_state['task_min_horsepower'][idx]
        max_tugs_allowed = problem_state['task_max_tugs'][idx]
        t_early = problem_state['task_time_window_lower'][idx]
        t_late = problem_state['task_time_window_upper'][idx]
        d_service = problem_state['task_service_distance'][idx]
        
        # Find candidate tugboats and their earliest availability
        tug_candidates = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else 0
            
            # Determine last node exit time
            if last_node == 0:
                available_time = 0.0
            else:
                s_speed = current_sol.task_service_speeds[last_node]
                available_time = current_sol.task_start_times[last_node] + (problem_state['task_service_distance'][last_node - 1] / speeds[s_speed])
            
            # Distance from last node to target task entrance
            dist_key = f'{last_node}_{target_task}' if last_node != 0 else f'0_{target_task}'
            dist_transit = problem_state['distance_matrix'].get(dist_key, 999.0)
            
            # Check feasibility at fastest transit speed
            min_transit_time = dist_transit / speeds[2]
            earliest_arrival = available_time + min_transit_time
            
            if earliest_arrival <= t_late:
                # Potential candidate. Store (earliest_arrival, HP, tug_id, dist_transit)
                tug_candidates.append({
                    'id': k,
                    'hp': problem_state['tugboat_horsepower'][k],
                    'earliest_arrival': earliest_arrival,
                    'dist': dist_transit,
                    'available_time': available_time
                })
        
        # Sort candidates by arrival time and HP efficiency
        tug_candidates.sort(key=lambda x: (x['earliest_arrival'], -x['hp']))
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_arrival_in_team = 0.0
        
        for cand in tug_candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            latest_arrival_in_team = max(latest_arrival_in_team, cand['earliest_arrival'])
            
            if current_hp >= hp_needed:
                break
        
        if current_hp >= hp_needed and len(selected_tugs) <= max_tugs_allowed:
            # Feasible team found
            start_time = max(latest_arrival_in_team, t_early)
            
            # Calculate transit speeds for selected tugs
            transit_speeds = []
            for tug in selected_tugs:
                # Use medium speed if possible, else fast
                dist = tug['dist']
                time_allowed = start_time - tug['available_time']
                if dist / speeds[1] <= time_allowed:
                    transit_speeds.append(1) # Medium
                else:
                    transit_speeds.append(2) # Fast
            
            # Choose service speed (prefer Medium for balance)
            service_speed = 1
            if start_time + (d_service / speeds[1]) > problem_state['planning_horizon']:
                service_speed = 2 # Must go fast to finish within horizon
                
            # Create the operator
            from .operators import AppendTaskOperator
            op = AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=target_task,
                start_time=start_time,
                service_speed=service_speed,
                transit_speeds_to=transit_speeds,
                transit_speeds_from=1 # Default return to depot speed
            )
            
            # Basic validation check before returning
            try:
                # Check if this task is already in the solution via some race condition
                if target_task in current_sol.task_start_times:
                    continue
                return op, algorithm_data
            except:
                continue

    return None, algorithm_data
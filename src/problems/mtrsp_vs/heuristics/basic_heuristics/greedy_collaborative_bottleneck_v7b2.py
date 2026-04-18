import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_bottleneck_v7b2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22 characteristics:
    1. Identifies tasks with high horsepower requirements that MUST be solved via collaboration.
    2. Prioritizes tasks with narrow time windows and high HP demand.
    3. Dynamically adjusts transit speeds to squeeze in 'bottleneck' tasks.
    4. Specifically targets the low CV (coefficient of variation) by looking for 
       non-obvious tugboat combinations that satisfy the HP constraint with minimal fuel.
    """
    
    # Extract problem state
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    dist_mat = problem_state['distance_matrix']
    current_sol = problem_state['current_solution']
    
    # Initialize solved tasks tracking
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Rank unsolved tasks by "Difficulty Index"
    # High HP demand + Narrow Time Window + Early Deadline
    def get_difficulty(tid):
        idx = tid - 1
        hp_req = task_min_hp[idx]
        tw_width = max(0.5, task_tw_u[idx] - task_tw_l[idx])
        return (hp_req / sum(tug_hp)) * 10.0 + (1.0 / tw_width) * 5.0 - (task_tw_l[idx] / 24.0)

    unsolved_tasks.sort(key=get_difficulty, reverse=True)
    
    # 2. Try to find a valid assignment for the most difficult task
    for target_task in unsolved_tasks:
        t_idx = target_task - 1
        req_hp = task_min_hp[t_idx]
        max_allowed_tugs = task_max_tugs[t_idx]
        
        # Calculate earliest possible arrival for each tugboat
        tugboat_options = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            if not route:
                curr_node = 0
                curr_time = 0.0
            else:
                last_task = route[-1]
                curr_node = last_task
                # Calculate finish time of last task
                s_speed = current_sol.task_service_speeds[last_task]
                s_time = task_dist[last_task-1] / speed_values[s_speed]
                curr_time = current_sol.task_start_times[last_task] + s_time
            
            # Distance from current location to target task entrance
            dist_key = f"{curr_node}_{target_task}"
            if dist_key not in dist_mat: continue
            d_to = dist_mat[dist_key]
            
            # Try different transit speeds (prefer fast if tight, slow if fuel saving possible)
            for v_level in [2, 1, 0]:
                transit_t = d_to / speed_values[v_level]
                arrival_time = curr_time + transit_t
                if arrival_time <= task_tw_u[t_idx]:
                    # This tugboat can make it
                    tugboat_options.append({
                        'id': k,
                        'arrival': arrival_time,
                        'hp': tug_hp[k],
                        'v_to': v_level
                    })
                    break # Found fastest/sufficient arrival
        
        # Sort tugboats by HP efficiency (highest HP first to satisfy constraint with fewer tugs)
        tugboat_options.sort(key=lambda x: x['hp'], reverse=True)
        
        # Try to form a team
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for tug in tugboat_options:
            selected_tugs.append(tug)
            current_hp += tug['hp']
            latest_arrival = max(latest_arrival, tug['arrival'])
            
            if current_hp >= req_hp:
                if len(selected_tugs) <= max_allowed_tugs:
                    # Valid team found!
                    start_time = max(latest_arrival, task_tw_l[t_idx])
                    
                    # Double check time window
                    if start_time <= task_tw_u[t_idx]:
                        # Strategy for Instance 22: Medium service speed is usually robust
                        service_speed = 1 
                        
                        # Build the operator
                        tug_ids = [t['id'] for t in selected_tugs]
                        v_to_list = [t['v_to'] for t in selected_tugs]
                        
                        # Calculate transit back to depot (v_from)
                        # Use medium speed (1) as default for transit from
                        
                        from __main__ import AppendTaskOperator
                        op = AppendTaskOperator(
                            tugboat_ids=tug_ids,
                            task_id=target_task,
                            start_time=start_time,
                            service_speed=service_speed,
                            transit_speeds_to=v_to_list,
                            transit_speeds_from=1
                        )
                        return op, algorithm_data
                else:
                    # Too many tugs needed, try next task
                    break
                    
    # Fallback: If no task can be appended, try to find any single-tugboat insertion
    # (Simplified logic for brevity as this is a specialized heuristic)
    return None, algorithm_data
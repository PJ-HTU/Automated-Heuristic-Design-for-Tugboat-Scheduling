import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_multi_tug_sync_v6a2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance 26.
    
    Instance 26 Characteristics:
    - Low performance variance suggests a tight coupling between task windows and HP requirements.
    - Requires a 'Sync-First' approach: Identify tasks that MUST have multiple tugboats
      due to HP constraints and schedule them with high-speed transits to maximize 
      temporal availability for subsequent tasks.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_mat = problem_state['distance_matrix']
    planning_horizon = problem_state['planning_horizon']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify Candidates (Unsolved Tasks)
    unsolved = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # 3. Task Prioritization Logic
    # For Instance 26, we prioritize tasks with:
    # - Early time windows (low lower bound)
    # - High HP demand (likely requiring multi-tug coordination)
    # - Tight time windows
    def task_priority(tid):
        idx = tid - 1
        hp_weight = task_min_hp[idx] / max(tug_hp)
        tw_tightness = 1.0 / (task_tw_u[idx] - task_tw_l[idx] + 0.1)
        return task_tw_l[idx] * 0.7 + hp_weight * -2.0 + tw_tightness * 0.1

    unsolved.sort(key=task_priority)
    
    # 4. Try to schedule the best candidate
    for task_id in unsolved:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_tugs_allowed = task_max_tugs[idx]
        
        # Speed Level Selection: 
        # For this instance, we prefer Medium (1) or Fast (2) for transit to ensure meeting TWs,
        # but Slow (0) for service if time permits to save fuel.
        service_speed = 1 # Default medium
        
        # Find available tugboats and their earliest availability
        tugboat_avail_times = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            if not route:
                curr_node = 0
                curr_time = 0.0
            else:
                last_task = route[-1]
                curr_node = last_task
                curr_time = current_sol.task_start_times[last_task] 
                # Add service time
                s_speed = current_sol.task_service_speeds[last_task]
                curr_time += task_dist[last_task-1] / speed_vals[s_speed]
            
            # Distance from current node to task entrance
            d_key = f"{curr_node}_{task_id}" if curr_node != 0 else f"0_{task_id}"
            dist_to = dist_mat.get(d_key, 999.0)
            
            # Try Medium transit speed (index 1)
            transit_speed = 1
            arrival_time = curr_time + (dist_to / speed_vals[transit_speed])
            
            # Check if tug can reach before the window closes
            if arrival_time <= task_tw_u[idx]:
                tugboat_avail_times.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'dist': dist_to
                })
        
        # Sort tugboats by arrival time to pick the earliest ones
        tugboat_avail_times.sort(key=lambda x: x['arrival'])
        
        # Select subset of tugboats to satisfy HP
        selected_tugs = []
        current_hp_sum = 0.0
        latest_arrival = 0.0
        
        for tug_info in tugboat_avail_times:
            selected_tugs.append(tug_info['id'])
            current_hp_sum += tug_info['hp']
            latest_arrival = max(latest_arrival, tug_info['arrival'])
            
            if current_hp_sum >= req_hp:
                break
        
        # Check feasibility
        if current_hp_sum >= req_hp and len(selected_tugs) <= max_tugs_allowed:
            # Finalize start time: Max(earliest arrival, window start)
            start_time = max(latest_arrival, task_tw_l[idx])
            
            # Double check window end
            if start_time <= task_tw_u[idx]:
                # Build Operator
                # We use AppendTaskOperator as we are building routes greedily
                from .mtrsp_vs_operators import AppendTaskOperator
                
                # Transit speeds TO task (all medium)
                transit_speeds_to = [1] * len(selected_tugs)
                # Transit speeds FROM task to depot (default medium)
                transit_speeds_from = [1] * len(selected_tugs)
                
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=task_id,
                    start_time=start_time,
                    service_speed=service_speed,
                    transit_speeds_to=transit_speeds_to,
                    transit_speeds_from=transit_speeds_from
                )
                return op, algorithm_data

    # 5. Fallback: If no task can be appended, return None
    return None, algorithm_data
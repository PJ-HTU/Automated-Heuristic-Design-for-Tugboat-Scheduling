import math
import random
from typing import List, Dict, Union, Tuple, Optional

def greedy_collaborative_sync_x7r2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Analysis of Instance #26 Characteristics:
    - Low CV indicates a dense or uniform distribution of tasks where standard regret 
      and slack-based heuristics fail to differentiate routes effectively.
    - Strategy: Focus on 'Collaborative Synchronization'. Instead of building routes 
      independently, this heuristic identifies tasks requiring high HP and clusters 
      available tugs to meet the demand at the earliest feasible window, using 
      adaptive speed selection to 'compact' the schedule.
    """
    
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    dist_matrix = problem_state['distance_matrix']
    speed_values = problem_state['speed_values']
    planning_horizon = problem_state['planning_horizon']
    
    solution = problem_state['current_solution']
    solved_tasks = set(solution.task_tugboats.keys())
    
    # Identify unsolved tasks
    unsolved = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # 2. Score tasks based on "Difficulty & Density"
    # For Instance 26, we prioritize tasks that have tight windows but high HP requirements
    def get_task_priority(tid):
        idx = tid - 1
        window_width = tw_upper[idx] - tw_lower[idx]
        hp_req = task_min_hp[idx]
        # Priority: Higher HP and tighter windows first
        return hp_req / (window_width + 0.5)

    unsolved.sort(key=get_task_priority, reverse=True)

    # 3. Find the best task and tugboat combination
    best_op = None
    
    for task_id in unsolved:
        idx = task_id - 1
        req_hp = task_min_hp[idx]
        max_k = task_max_tugs[idx]
        
        # Determine current status of tugboats
        tugboat_avail_time = []
        tugboat_last_node = []
        for k in range(num_tugs):
            route = solution.routes[k]
            if not route:
                tugboat_avail_time.append(0.0)
                tugboat_last_node.append(-1)
            else:
                last_task = route[-1]
                # Estimate end time of last task
                # In this framework, we'd ideally use the state, but we can approximate:
                s_speed = solution.task_service_speeds[last_task]
                duration = task_dist[last_task-1] / speed_values[s_speed]
                tugboat_avail_time.append(solution.task_start_times[last_task] + duration)
                tugboat_last_node.append(last_task)

        # Try to find a group of tugboats that can satisfy HP
        # Sort tugboats by arrival time to this task
        candidate_tugs = []
        for k in range(num_tugs):
            # Try transit speeds (0, 1, 2) - default to medium (1) for estimation
            d_key = f"{tugboat_last_node[k] if tugboat_last_node[k] != -1 else 0}_{task_id}"
            dist = dist_matrix.get(d_key, 1000.0)
            transit_time = dist / speed_values[1]
            arrival_time = tugboat_avail_time[k] + transit_time
            
            if arrival_time <= tw_upper[idx]:
                candidate_tugs.append({
                    'id': k,
                    'arrival': arrival_time,
                    'hp': tug_hp[k],
                    'dist': dist
                })
        
        candidate_tugs.sort(key=lambda x: x['arrival'])
        
        # Pick subset of tugs to meet HP
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = 0.0
        
        for ct in candidate_tugs:
            selected_tugs.append(ct)
            current_hp += ct['hp']
            latest_arrival = max(latest_arrival, ct['arrival'])
            
            if current_hp >= req_hp:
                break
        
        if current_hp >= req_hp and len(selected_tugs) <= max_k:
            # Found a feasible set!
            start_time = max(latest_arrival, tw_lower[idx])
            
            # Speed Selection: If tight on time, use fast service (2), else medium (1)
            # For Instance 26, we prefer medium to save fuel unless near window end
            service_speed = 1
            if start_time + (task_dist[idx] / speed_values[1]) > planning_horizon:
                service_speed = 2
            
            # Determine transit speeds for each selected tug
            t_speeds_to = []
            for st in selected_tugs:
                # Use faster transit if it helps start the task earlier
                dist_to = st['dist']
                if st['arrival'] > tw_lower[idx]:
                    t_speeds_to.append(2) # Fast
                else:
                    t_speeds_to.append(1) # Medium
            
            # Create the operator
            from .mtrsp_vs_operators import AppendTaskOperator
            best_op = AppendTaskOperator(
                tugboat_ids=[st['id'] for st in selected_tugs],
                task_id=task_id,
                start_time=start_time,
                service_speed=service_speed,
                transit_speeds_to=t_speeds_to
            )
            break # Found the highest priority task we can satisfy

    return best_op, algorithm_data
import math
import random
from typing import List, Dict, Tuple, Union, Optional

def greedy_collaborative_insertion_v8p2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #22. 
    Focuses on high-demand tasks by identifying pairs/groups of tugboats 
    with synchronized time windows to satisfy horsepower requirements 
    while minimizing fuel via speed synchronization.
    """
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_values = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify candidate tasks (unsolved)
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    if not unsolved_tasks:
        return None, algorithm_data

    # Sort tasks by a combination of HP demand and TW tightness
    # Instance #22 often has many tasks with high HP requiring multiple tugs
    unsolved_tasks.sort(key=lambda x: (task_min_hp[x-1] / sum(tug_hp), tw_lower[x-1]), reverse=True)

    # 3. Try to insert the most challenging task
    for task_id in unsolved_tasks:
        t_idx = task_id - 1
        min_hp_needed = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Find tugboats and their current status
        tugboat_avail_times = []
        tugboat_last_nodes = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            if not route:
                tugboat_avail_times.append(0.0)
                tugboat_last_nodes.append(-1) # Depot
            else:
                last_task = route[-1]
                # Estimate arrival at last task + service time
                s_speed = current_sol.task_service_speeds[last_task]
                s_time = task_dist[last_task-1] / speed_values[s_speed]
                finish_time = current_sol.task_start_times[last_task] + s_time
                tugboat_avail_times.append(finish_time)
                tugboat_last_nodes.append(last_task)

        # Filter tugboats that can reach the task within TW
        candidates = []
        for k in range(num_tugs):
            last_node = tugboat_last_nodes[k]
            node_key = f'0_{task_id}' if last_node == -1 else f'{last_node}_{task_id}'
            d_transit = dist_matrix.get(node_key, 1000.0)
            
            # Try fastest speed to check feasibility
            min_transit_time = d_transit / speed_values[2]
            earliest_arrival = tugboat_avail_times[k] + min_transit_time
            
            if earliest_arrival <= tw_upper[t_idx]:
                # Score based on HP and distance
                score = tug_hp[k] / (d_transit + 1.0)
                candidates.append({'id': k, 'earliest': earliest_arrival, 'hp': tug_hp[k], 'score': score})
        
        # Sort candidates to pick best HP contributors
        candidates.sort(key=lambda x: x['score'], reverse=True)
        
        # Try to form a coalition
        selected_tugs = []
        current_hp = 0.0
        required_start_time = tw_lower[t_idx]
        
        for cand in candidates:
            selected_tugs.append(cand['id'])
            current_hp += cand['hp']
            required_start_time = max(required_start_time, cand['earliest'])
            
            if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
                # Valid coalition found
                if required_start_time <= tw_upper[t_idx]:
                    # Determine transit speeds for each tug
                    transit_speeds = []
                    for tug_id in selected_tugs:
                        last_node = tugboat_last_nodes[tug_id]
                        node_key = f'0_{task_id}' if last_node == -1 else f'{last_node}_{task_id}'
                        d_transit = dist_matrix.get(node_key, 0.0)
                        
                        # Select slowest speed that meets the start time
                        chosen_v = 0
                        for v_idx in range(3):
                            if tugboat_avail_times[tug_id] + (d_transit / speed_values[v_idx]) <= required_start_time + 1e-6:
                                chosen_v = v_idx
                                break
                        transit_speeds.append(chosen_v)
                    
                    # Choose service speed (prefer slow to save fuel if time allows)
                    chosen_service_speed = 0
                    if required_start_time + (task_dist[t_idx] / speed_values[0]) > problem_state['planning_horizon']:
                        chosen_service_speed = 1
                        if required_start_time + (task_dist[t_idx] / speed_values[1]) > problem_state['planning_horizon']:
                            chosen_service_speed = 2

                    # Return Operator
                    from .operators import AppendTaskOperator
                    return AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=required_start_time,
                        service_speed=chosen_service_speed,
                        transit_speeds_to=transit_speeds,
                        transit_speeds_from=[1] * len(selected_tugs) # Default medium for return
                    ), algorithm_data
                else:
                    break # Too late
            if len(selected_tugs) >= max_tugs_allowed:
                break

    return None, algorithm_data
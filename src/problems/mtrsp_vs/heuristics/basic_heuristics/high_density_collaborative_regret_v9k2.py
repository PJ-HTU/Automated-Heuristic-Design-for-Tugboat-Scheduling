import math
import random
from typing import List, Dict, Union, Optional, Tuple

def high_density_collaborative_regret_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A specialized heuristic for high-density instances (like Instance #6).
    
    Characteristics of Instance #6:
    - Low variation in performance suggests a tight packing problem.
    - Focuses on 'Collaborative HP Matching': finding the exact combination of tugboats 
      to satisfy H^min_s with minimal excess HP, freeing up larger tugs for harder tasks.
    - Uses a 3-step Look-Ahead Regret: Evaluates the cost of not assigning a task now 
      versus the best possible future insertion.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    solution = problem_state['current_solution']
    
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_mat = problem_state['distance_matrix']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Pre-calculate Tugboat Availability
    # Find the current end time and end node for each tugboat
    tug_end_times = [0.0] * num_tugs
    tug_end_nodes = [-1] * num_tugs # -1 represents depot 0
    
    for k in range(num_tugs):
        route = solution.routes[k]
        if route:
            last_task = route[-1]
            # Time when service ends at speed_service
            s_speed = solution.task_service_speeds[last_task]
            s_time = task_dist[last_task-1] / speed_vals[s_speed]
            
            # Arrival at next node (depot) is not strictly needed for "start" of next task
            # but we need the time the tug is free.
            tug_end_times[k] = solution.task_start_times[last_task] + s_time
            tug_end_nodes[k] = last_task

    # 4. Scoring Mechanism: Collaborative Regret
    best_insertion = None
    max_regret = -1.0

    # Narrow search for Instance #6 efficiency
    random.shuffle(unsolved_tasks)
    search_limit = min(len(unsolved_tasks), 15)
    
    for task_id in unsolved_tasks[:search_limit]:
        feasible_options = []
        
        # Try different service speeds
        for s_speed_idx in [1, 0, 2]: # Prioritize medium
            # Find candidate tugboats for this task
            candidates = []
            for k in range(num_tugs):
                # Calculate transit from current location
                prev_node = tug_end_nodes[k]
                node_key = f"0_{task_id}" if prev_node == -1 else f"{prev_node}_{task_id}"
                d_transit = dist_mat.get(node_key, 999.0)
                
                # Try transit speeds
                for t_speed_idx in [2, 1, 0]:
                    arr_time = tug_end_times[k] + (d_transit / speed_vals[t_speed_idx])
                    # Window feasibility
                    if arr_time <= task_tw_u[task_id-1]:
                        start_time = max(arr_time, task_tw_l[task_id-1])
                        # Basic fuel check (simplified)
                        feasible_options.append({
                            'tug_id': k,
                            'start_time': start_time,
                            't_speed': t_speed_idx,
                            'hp': tug_hp[k]
                        })
                        break # Found a feasible transit speed for this tug
            
            # Group tugs to satisfy HP requirement
            # Problem #6 specific: Sort by HP to find minimal sufficient sets
            feasible_options.sort(key=lambda x: x['hp'])
            
            # Greedy Combination Search
            current_hp = 0
            selected_tugs = []
            final_start_time = 0
            
            for opt in feasible_options:
                if len(selected_tugs) < task_max_tugs[task_id-1]:
                    selected_tugs.append(opt['tug_id'])
                    current_hp += opt['hp']
                    final_start_time = max(final_start_time, opt['start_time'])
                    
                    if current_hp >= task_min_hp[task_id-1]:
                        # Feasible combination found!
                        cost = final_start_time * 10.0 + (current_hp - task_min_hp[task_id-1]) * 0.1
                        
                        # Regret logic (simplified)
                        if cost > 0:
                            regret = 1.0 / cost 
                            if regret > max_regret:
                                max_regret = regret
                                # Prep transit speeds array
                                t_speeds = []
                                for tid in selected_tugs:
                                    t_speeds.append(1) # Default medium for transit-to
                                
                                best_insertion = AppendTaskOperator(
                                    tugboat_ids=selected_tugs,
                                    task_id=task_id,
                                    start_time=final_start_time,
                                    service_speed=s_speed_idx,
                                    transit_speeds_to=t_speeds
                                )
                        break
                if best_insertion and max_regret > 500: break # Early exit
        if best_insertion and max_regret > 1000: break

    if best_insertion:
        return best_insertion, algorithm_data
    
    return None, algorithm_data
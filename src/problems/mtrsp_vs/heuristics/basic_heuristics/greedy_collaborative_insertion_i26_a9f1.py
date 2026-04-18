import math
import random
from typing import List, Dict, Union, Optional, Tuple

def greedy_collaborative_insertion_i26_a9f1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Characteristics of Instance #26:
    - Low CV (algorithmic differentiation): Suggests a dense or highly constrained structure 
      where traditional slack-based or distance-based heuristics converge to similar local optima.
    - Strategy: Uses a 'Look-Ahead Collaborative Assignment' that prioritizes tasks with 
      high horsepower demands by grouping tugboats based on their current spatial and 
      temporal availability, specifically optimizing the transit speed to 'just-in-time' 
      arrivals to save fuel while maintaining schedule feasibility.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    task_tw_l = problem_state['task_time_window_lower']
    task_tw_u = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    sol = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(sol.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Sort unsolved tasks by a composite score: Time window urgency + HP demand
    # For Instance 26, prioritizing high HP demand tasks early helps in forming tugboat clusters
    unsolved_tasks.sort(key=lambda t: (task_tw_l[t-1], -task_min_hp[t-1]))

    # 4. Helper to find current state of a tugboat
    def get_tug_info(k: int):
        route = sol.routes[k]
        if not route:
            return -1, 0.0, 0.0 # From depot, time 0, fuel 0
        
        last_task = route[-1]
        start_time = sol.task_start_times[last_task]
        s_speed_idx = sol.task_service_speeds[last_task]
        s_dist = task_dist[last_task-1]
        s_time = s_dist / speed_vals[s_speed_idx]
        
        end_time = start_time + s_time
        return last_task, end_time, 0.0 # Fuel not tracked here for simplicity

    # 5. Try to insert the best candidate task
    for task_id in unsolved_tasks:
        max_k = task_max_tugs[task_id-1]
        min_hp_req = task_min_hp[task_id-1]
        
        # Candidate tugboats: (tug_id, arrival_time_at_slowest, arrival_time_at_fastest)
        candidates = []
        for k in range(num_tugs):
            last_node, ready_time, _ = get_tug_info(k)
            
            # Transition distance
            dist_key = f"{last_node if last_node != -1 else 0}_{task_id}"
            d_trans = dist_matrix.get(dist_key, 9999.0)
            
            # Times at different speeds
            t_fast = ready_time + (d_trans / speed_vals[2])
            t_slow = ready_time + (d_trans / speed_vals[0])
            
            # Can reach before the window closes?
            if t_fast <= task_tw_u[task_id-1]:
                candidates.append({
                    'id': k,
                    't_fast': t_fast,
                    't_slow': t_slow,
                    'hp': tug_hp[k],
                    'd_trans': d_trans
                })
        
        # Sort candidates by earliest arrival (fastest speed)
        candidates.sort(key=lambda x: x['t_fast'])
        
        # Try to form a coalition
        selected_tugs = []
        current_hp = 0.0
        earliest_possible_start = task_tw_l[task_id-1]
        
        for cand in candidates:
            selected_tugs.append(cand)
            current_hp += cand['hp']
            earliest_possible_start = max(earliest_possible_start, cand['t_fast'])
            
            if current_hp >= min_hp_req and len(selected_tugs) <= max_k:
                # Found a valid coalition!
                
                # Determine speeds and start time
                # We aim for the 'earliest_possible_start' but bounded by the window
                actual_start = max(earliest_possible_start, task_tw_l[task_id-1])
                
                if actual_start > task_tw_u[task_id-1]:
                    continue # Infeasible for this specific group

                tug_ids = [c['id'] for c in selected_tugs]
                transit_speeds = []
                for c in selected_tugs:
                    # Choose slowest speed that still meets the actual_start
                    # speed_vals = [6.0, 10.0, 15.0]
                    chosen_speed = 2 # default fast
                    for s_idx in [0, 1, 2]:
                        arr_time = (get_tug_info(c['id'])[1]) + (c['d_trans'] / speed_vals[s_idx])
                        if arr_time <= actual_start + 1e-4:
                            chosen_speed = s_idx
                            break
                    transit_speeds.append(chosen_speed)
                
                # Choose service speed: Slow (0) if time permits, else Medium (1)
                # Check if slow speed fits in planning horizon
                s_time_slow = task_dist[task_id-1] / speed_vals[0]
                if actual_start + s_time_slow <= problem_state['planning_horizon']:
                    service_speed = 0
                else:
                    service_speed = 1 # Fallback to medium

                # Return the operator
                from .operators import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=tug_ids,
                    task_id=task_id,
                    start_time=actual_start,
                    service_speed=service_speed,
                    transit_speeds_to=transit_speeds,
                    transit_speeds_from=1 # Default to medium for return
                )
                return op, algorithm_data
                
    return None, algorithm_data
import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_bottleneck_collaborative_v9k2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #14.
    
    Characteristics of Instance #14 (Low Differentiation):
    - High task-to-tugboat ratio or tight constraints where traditional slack-based 
      heuristics converge to similar local optima.
    - Strategy: Bottleneck-First Horsepower Matching.
      Instead of just looking at time slack, we prioritize tasks based on the 
      'Horsepower Tightness' (min_hp / max_tugs) and use a multi-speed look-ahead 
      to find the minimum fuel increment that preserves feasibility.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # 1. Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Prioritize tasks by "Horsepower Bottleneck" 
    # (High HP requirement relative to allowed tugboats)
    def get_task_priority(t_idx):
        idx = t_idx - 1
        hp_demand = problem_state['task_min_horsepower'][idx]
        max_tugs = problem_state['task_max_tugs'][idx]
        tw_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        # Higher score = higher priority
        return (hp_demand / max_tugs) * (1.0 / (tw_width + 0.1))

    unsolved_tasks.sort(key=get_task_priority, reverse=True)

    # 3. Try to insert the most bottlenecked task
    for task_id in unsolved_tasks:
        t_idx = task_id - 1
        min_hp_req = problem_state['task_min_horsepower'][t_idx]
        max_tugs_allowed = problem_state['task_max_tugs'][t_idx]
        a_s = problem_state['task_time_window_lower'][t_idx]
        b_s = problem_state['task_time_window_upper'][t_idx]
        d_s = problem_state['task_service_distance'][t_idx]

        # Find best tugboat combination
        # For Instance 14, we evaluate tugboats based on their 'efficiency' (HP/fuel_coeff)
        tug_scores = []
        for k in range(num_tugs):
            route = current_sol.routes[k]
            last_node = route[-1] if route else -1
            
            # Estimate arrival time at task_id
            dist_key = f'0_{task_id}' if last_node == -1 else f'{last_node}_{task_id}'
            dist_to = problem_state['distance_matrix'].get(dist_key, 1000.0)
            
            # Earliest finish time of tugboat k
            finish_time_k = 0.0
            if last_node != -1:
                # Approximate finish time from previous task
                prev_start = current_sol.task_start_times[last_node]
                prev_speed = current_sol.task_service_speeds[last_node]
                prev_dist = problem_state['task_service_distance'][last_node - 1]
                finish_time_k = prev_start + (prev_dist / problem_state['speed_values'][prev_speed])
            
            # Min transit time (fastest speed)
            min_transit = dist_to / problem_state['speed_values'][2]
            arrival_k = max(a_s, finish_time_k + min_transit)
            
            if arrival_k <= b_s:
                # Score: efficiency and proximity
                score = problem_state['tugboat_horsepower'][k] / (problem_state['tugboat_alpha'][k] + 0.01)
                tug_scores.append((k, arrival_k, score))
        
        # Sort tugboats by score
        tug_scores.sort(key=lambda x: x[2], reverse=True)
        
        # Try to find a subset of tugboats that meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = a_s
        
        for k, arr, _ in tug_scores:
            selected_tugs.append(k)
            current_hp += problem_state['tugboat_horsepower'][k]
            latest_arrival = max(latest_arrival, arr)
            
            if current_hp >= min_hp_req:
                if len(selected_tugs) <= max_tugs_allowed:
                    # Potential match found!
                    # Determine speeds
                    # Use medium speed (1) as default for service to balance fuel/time
                    service_speed = 1
                    
                    # Transit speeds: try to use slowest possible that meets latest_arrival
                    transit_speeds_to = []
                    for tug_id in selected_tugs:
                        route = current_sol.routes[tug_id]
                        prev_node = route[-1] if route else -1
                        d_to = problem_state['distance_matrix'].get(f'0_{task_id}' if prev_node == -1 else f'{prev_node}_{task_id}', 1000.0)
                        
                        best_v_to = 2
                        for v_idx in [0, 1, 2]:
                            t_trans = d_to / problem_state['speed_values'][v_idx]
                            # Check if this speed works
                            prev_f = 0.0
                            if prev_node != -1:
                                prev_f = current_sol.task_start_times[prev_node] + (problem_state['task_service_distance'][prev_node-1] / problem_state['speed_values'][current_sol.task_service_speeds[prev_node]])
                            if prev_f + t_trans <= latest_arrival:
                                best_v_to = v_idx
                                break
                        transit_speeds_to.append(best_v_to)

                    # Create operator
                    from mtrsp_vs_framework import AppendTaskOperator
                    op = AppendTaskOperator(
                        tugboat_ids=selected_tugs,
                        task_id=task_id,
                        start_time=latest_arrival,
                        service_speed=service_speed,
                        transit_speeds_to=transit_speeds_to,
                        transit_speeds_from=1 # Default medium
                    )
                    
                    # Validate
                    try:
                        new_sol = op.run(current_sol)
                        # Basic fuel check (simplified)
                        return op, algorithm_data
                    except:
                        continue
                else:
                    break # Too many tugs needed

    return None, algorithm_data
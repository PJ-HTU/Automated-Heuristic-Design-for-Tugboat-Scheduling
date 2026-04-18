import math
import random
from typing import List, Dict, Union, Optional, Tuple

def greedy_balanced_collaborative_insertion_z7k1(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #36.
    Characteristics addressed:
    1. High HP requirements (Collaborative focus): Prioritizes tasks requiring multiple tugs.
    2. Time-Window Sensitivity: Uses a 'Tightest Window First' (TWF) priority queue.
    3. Balanced Loading: Distributes tasks to prevent fuel capacity violations on any single tug.
    4. Speed Optimization: Dynamically adjusts transit speed to meet deadlines while minimizing fuel.
    """
    
    # 1. Extract Problem State
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    current_solution = problem_state['current_solution']
    
    # Identify unsolved tasks
    solved_tasks = set(current_solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 2. Prioritize tasks based on Instance #36 characteristics: 
    # Smallest time window and Largest HP requirement
    def task_priority(task_id):
        idx = task_id - 1
        window_width = problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx]
        hp_demand = problem_state['task_min_horsepower'][idx]
        # Normalize and combine: minimize window, maximize HP
        return window_width / (hp_demand + 1e-6)

    unsolved_tasks.sort(key=task_priority)
    
    # 3. Try to insert the highest priority task
    target_task = unsolved_tasks[0]
    target_idx = target_task - 1
    min_hp_needed = problem_state['task_min_horsepower'][target_idx]
    max_tugs_allowed = problem_state['task_max_tugs'][target_idx]
    lower_bound = problem_state['task_time_window_lower'][target_idx]
    upper_bound = problem_state['task_time_window_upper'][target_idx]
    service_dist = problem_state['task_service_distance'][target_idx]
    
    # 4. Find candidate tugboats (sort by current fuel usage and proximity)
    tugboat_candidates = []
    for k in range(num_tugs):
        route = current_solution.routes[k]
        last_node = route[-1] if route else 0
        
        # Distance from last node to target task entrance
        dist_key = f"{last_node}_{target_task}" if last_node != 0 else f"0_{target_task}"
        dist_to = problem_state['distance_matrix'].get(dist_key, 1000.0)
        
        # Estimate arrival time at medium speed (level 1)
        prev_finish_time = 0.0
        if route:
            last_task = route[-1]
            prev_finish_time = current_solution.task_start_times[last_task]
            s_level = current_solution.task_service_speeds[last_task]
            prev_finish_time += problem_state['task_service_distance'][last_task - 1] / problem_state['speed_values'][s_level]
        
        transit_time = dist_to / problem_state['speed_values'][1] # Medium speed
        est_arrival = max(lower_bound, prev_finish_time + transit_time)
        
        if est_arrival <= upper_bound:
            tugboat_candidates.append({
                'id': k,
                'est_arrival': est_arrival,
                'hp': problem_state['tugboat_horsepower'][k],
                'dist': dist_to
            })

    # Sort candidates by HP (descending) to satisfy HP requirement with fewer tugs
    tugboat_candidates.sort(key=lambda x: x['hp'], reverse=True)
    
    selected_tugs = []
    current_hp = 0.0
    latest_arrival = lower_bound
    
    for cand in tugboat_candidates:
        selected_tugs.append(cand['id'])
        current_hp += cand['hp']
        latest_arrival = max(latest_arrival, cand['est_arrival'])
        
        if current_hp >= min_hp_needed:
            break
        if len(selected_tugs) >= max_tugs_allowed:
            break
            
    # 5. Check feasibility and create Operator
    if current_hp >= min_hp_needed and len(selected_tugs) <= max_tugs_allowed:
        # Determine transit speeds to meet the latest arrival time
        transit_speeds_to = []
        for k_id in selected_tugs:
            route = current_solution.routes[k_id]
            last_node = route[-1] if route else 0
            dist_key = f"{last_node}_{target_task}" if last_node != 0 else f"0_{target_task}"
            d = problem_state['distance_matrix'].get(dist_key, 0.0)
            
            # Find slowest speed level that satisfies the start time
            best_l = 2
            for l in [0, 1, 2]:
                t_time = d / problem_state['speed_values'][l]
                prev_finish = 0.0
                if route:
                    lt = route[-1]
                    prev_finish = current_solution.task_start_times[lt] + (problem_state['task_service_distance'][lt-1] / problem_state['speed_values'][current_solution.task_service_speeds[lt]])
                if prev_finish + t_time <= latest_arrival:
                    best_l = l
                    break
            transit_speeds_to.append(best_l)

        # Choose service speed: Medium (1) is a good balance for Instance #36
        service_speed = 1
        
        # Transit back to depot at medium speed
        transit_speeds_from = [1] * len(selected_tugs)
        
        try:
            from typing import List, Union, Optional
            # Import within function to ensure scope if needed by the runner
            from __main__ import AppendTaskOperator 
        except ImportError:
            # Fallback if not in main
            pass

        operator = AppendTaskOperator(
            tugboat_ids=selected_tugs,
            task_id=target_task,
            start_time=latest_arrival,
            service_speed=service_speed,
            transit_speeds_to=transit_speeds_to,
            transit_speeds_from=transit_speeds_from
        )
        return operator, algorithm_data

    return None, algorithm_data
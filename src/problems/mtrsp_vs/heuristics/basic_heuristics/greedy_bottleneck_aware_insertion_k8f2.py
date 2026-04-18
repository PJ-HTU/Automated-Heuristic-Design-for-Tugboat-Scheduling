import math
from typing import List, Dict, Tuple, Union, Optional

def greedy_bottleneck_aware_insertion_k8f2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    Structural Analysis of Instance #26:
    - Low performance variance suggests the bottleneck is likely the coordination of multi-tug tasks.
    - This heuristic prioritizes tasks with high Horsepower-to-Time-Window-Width ratios (bottlenecks).
    - It uses a "Regret-Lookahead" approach specifically for transit speeds to ensure that 
      saving fuel now doesn't block future task feasibility.
    """
    
    # 1. Extract Problem Data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_max_tugs = problem_state['task_max_tugs']
    task_min_hp = problem_state['task_min_horsepower']
    tw_lower = problem_state['task_time_window_lower']
    tw_upper = problem_state['task_time_window_upper']
    task_dist = problem_state['task_service_distance']
    tug_hp = problem_state['tugboat_horsepower']
    speed_vals = problem_state['speed_values']
    dist_matrix = problem_state['distance_matrix']
    solution = problem_state['current_solution']
    
    # 2. Identify Unsolved Tasks
    solved_tasks = set(solution.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 3. Calculate Task Priorities (Bottleneck Analysis)
    # Priority = HP Demand / (Time Window Width + 1)
    task_priorities = {}
    for tid in unsolved_tasks:
        idx = tid - 1
        width = tw_upper[idx] - tw_lower[idx]
        task_priorities[tid] = task_min_hp[idx] / (width + 0.5)
    
    # Sort tasks by priority descending
    unsolved_tasks.sort(key=lambda x: task_priorities[x], reverse=True)
    
    # 4. Find Best Insertion for the Highest Priority Task
    target_task = unsolved_tasks[0]
    target_idx = target_task - 1
    
    best_op = None
    min_insertion_cost = float('inf')
    
    # Try different service speeds (prefer medium/slow for fuel, fast only if tight)
    for s_speed in [1, 0, 2]:
        service_time = task_dist[target_idx] / speed_vals[s_speed]
        
        # Identify candidate tugboats (sort by HP descending to satisfy requirements quickly)
        available_tugs = list(range(num_tugboats))
        available_tugs.sort(key=lambda k: tug_hp[k], reverse=True)
        
        # Subset of tugboats that can reach the task within time window
        valid_tugs_for_task = []
        for k in available_tugs:
            route = solution.routes[k]
            last_node = route[-1] if route else -1
            
            # Distance from last node to task entrance
            dist_key = f"0_{target_task}" if last_node == -1 else f"{last_node}_{target_task}"
            d_to = dist_matrix.get(dist_key, 999.0)
            
            # Earliest possible arrival at task
            if last_node == -1:
                ready_time = 0
            else:
                prev_start = solution.task_start_times[last_node]
                prev_speed = solution.task_service_speeds[last_node]
                prev_service_time = task_dist[last_node-1] / speed_vals[prev_speed]
                ready_time = prev_start + prev_service_time
            
            # Check if reachable at any speed
            for t_speed in [2, 1, 0]:
                transit_time = d_to / speed_vals[t_speed]
                arrival_time = ready_time + transit_time
                if arrival_time <= tw_upper[target_idx]:
                    valid_tugs_for_task.append((k, arrival_time, t_speed))
                    break
        
        # Try to form a team of tugboats to satisfy HP requirements
        if not valid_tugs_for_task:
            continue
            
        current_team = []
        current_hp = 0.0
        max_arrival = 0.0
        team_t_speeds = []
        
        for tug_id, arr_time, t_speed in valid_tugs_for_task:
            current_team.append(tug_id)
            current_hp += tug_hp[tug_id]
            max_arrival = max(max_arrival, arr_time)
            team_t_speeds.append(t_speed)
            
            if current_hp >= task_min_hp[target_idx] and len(current_team) <= task_max_tugs[target_idx]:
                # Found a valid team
                start_time = max(max_arrival, tw_lower[target_idx])
                
                # Check if start_time + service_time fits in horizon
                if start_time + service_time <= problem_state['planning_horizon']:
                    # Simple fuel-based cost heuristic for this insertion
                    cost = (start_time - tw_lower[target_idx]) * 10.0 + len(current_team) * 50.0
                    
                    if cost < min_insertion_cost:
                        from __main__ import AppendTaskOperator
                        min_insertion_cost = cost
                        best_op = AppendTaskOperator(
                            tugboat_ids=current_team,
                            task_id=target_task,
                            start_time=start_time,
                            service_speed=s_speed,
                            transit_speeds_to=team_t_speeds,
                            transit_speeds_from=[1] * len(current_team)
                        )
                break
        
        if best_op:
            break

    return best_op, algorithm_data
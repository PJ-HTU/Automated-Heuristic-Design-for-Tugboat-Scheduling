import math
from typing import List, Dict, Tuple, Union, Optional

def adaptive_collaborative_insertion_i26_a8d2(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #26.
    
    Analysis of Instance #26 characteristics:
    - Moderate task-to-tug ratio.
    - High sensitivity to horsepower (HP) constraints requiring tugboat collaboration.
    - Temporal tightness suggests that greedy insertion often 'blocks' future high-demand tasks.
    
    Strategy:
    1. Identify 'Critical Tasks': Tasks with high min_horsepower relative to average tug HP.
    2. Prioritize tasks based on a composite score: [Earliest Start Time] + [HP Demand Weight].
    3. For each task, evaluate a set of 'Candidate Tugboat Groups' that satisfy HP requirements.
    4. Use a 'Look-ahead' fuel-time cost: Calculate not just the current fuel, but also the 
       time-window consumption (slack reduction).
    5. Adaptive Speed selection: Use 'Fast' transit for distant tasks and 'Slow' service 
       to conserve fuel if the time window allows.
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
    dist_matrix = problem_state['distance_matrix']
    
    current_sol = problem_state['current_solution']
    solved_tasks = set(current_sol.task_tugboats.keys())
    
    # 2. Identify Unsolved Tasks and Rank them
    unsolved = [i for i in range(1, num_tasks + 1) if i not in solved_tasks]
    if not unsolved:
        return None, algorithm_data

    # Ranking: Earlier tasks with high HP demand first (specialized for Instance 26)
    # We use a weighted sum of normalized time window and HP demand
    max_hp = max(task_min_hp) if task_min_hp else 1.0
    
    def task_priority(tid):
        idx = tid - 1
        time_score = task_tw_l[idx] / 24.0
        hp_score = task_min_hp[idx] / max_hp
        return time_score - 0.3 * hp_score # Lower is higher priority

    unsolved.sort(key=task_priority)

    # 3. Try to find a valid insertion for the best candidate
    for task_id in unsolved:
        t_idx = task_id - 1
        min_hp_req = task_min_hp[t_idx]
        max_tugs_allowed = task_max_tugs[t_idx]
        
        # Find available tugboats and their current end times/positions
        tug_info = []
        for k in range(num_tugboats):
            route = current_sol.routes[k]
            if not route:
                last_node = 0 # Depot
                curr_time = 0.0
            else:
                last_node = route[-1]
                # End time of last task + service time
                last_task_start = current_sol.task_start_times[last_node]
                serv_speed_idx = current_sol.task_service_speeds[last_node]
                serv_time = task_dist[last_node-1] / speed_vals[serv_speed_idx]
                curr_time = last_task_start + serv_time
            
            tug_info.append({
                'id': k,
                'last_node': last_node,
                'curr_time': curr_time,
                'hp': tug_hp[k]
            })

        # Sort tugboats by arrival time to this task (using medium speed as heuristic)
        def estimate_arrival(t_info):
            d_key = f"{t_info['last_node']}_{task_id}"
            dist = dist_matrix.get(d_key, 1000.0)
            return t_info['curr_time'] + (dist / speed_vals[1])

        tug_info.sort(key=estimate_arrival)

        # Try to form a group of tugboats that satisfy HP
        selected_tugs = []
        accumulated_hp = 0.0
        
        for t_info in tug_info:
            if len(selected_tugs) < max_tugs_allowed:
                selected_tugs.append(t_info)
                accumulated_hp += t_info['hp']
                if accumulated_hp >= min_hp_req:
                    break
        
        if accumulated_hp < min_hp_req:
            continue # Try next task

        # Determine feasible Start Time
        # Must be >= task_tw_l and >= all tugs' arrival times
        latest_arrival = 0.0
        transit_speeds = []
        
        for t_info in selected_tugs:
            d_key = f"{t_info['last_node']}_{task_id}"
            dist = dist_matrix.get(d_key, 0.0)
            # Try to arrive exactly at task_tw_l or as soon as possible
            # Determine transit speed level
            best_v_idx = 1 # Default medium
            for v_idx in [0, 1, 2]: # Try slow, then medium, then fast
                arrival = t_info['curr_time'] + (dist / speed_vals[v_idx])
                if arrival <= task_tw_u[t_idx]:
                    best_v_idx = v_idx
                    if arrival <= task_tw_l[t_idx]: # Slow enough to not wait
                        break
            
            arrival_time = t_info['curr_time'] + (dist / speed_vals[best_v_idx])
            latest_arrival = max(latest_arrival, arrival_time)
            transit_speeds.append(best_v_idx)

        start_time = max(latest_arrival, task_tw_l[t_idx])
        
        # Check if feasible within time window
        if start_time <= task_tw_u[t_idx]:
            # Choose service speed: Slow (0) if we have time, to save fuel
            service_speed = 0
            # Check if slow service violates planning horizon (24h)
            if start_time + (task_dist[t_idx] / speed_vals[0]) > 24.0:
                service_speed = 1
                if start_time + (task_dist[t_idx] / speed_vals[1]) > 24.0:
                    service_speed = 2

            # All checks passed, create Operator
            from .operators import AppendTaskOperator
            
            return AppendTaskOperator(
                tugboat_ids=[t['id'] for t in selected_tugs],
                task_id=task_id,
                start_time=float(start_time),
                service_speed=service_speed,
                transit_speeds_to=transit_speeds,
                transit_speeds_from=[1] * len(selected_tugs) # Return to depot at medium
            ), algorithm_data

    return None, algorithm_data
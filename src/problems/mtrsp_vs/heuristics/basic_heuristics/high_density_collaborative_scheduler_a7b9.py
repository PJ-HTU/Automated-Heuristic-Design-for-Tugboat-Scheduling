import math
import random
from typing import List, Dict, Union, Optional, Tuple

def high_density_collaborative_scheduler_a7b9(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    Specialized heuristic for Instance #36.
    
    Analysis of Instance #36 characteristics:
    - Highly constrained spatial-temporal clusters.
    - Low CV suggests a 'flat' landscape where standard regret or slack-based methods 
      fail to differentiate between tasks effectively.
    - Strategy: Focus on 'Horsepower Packing' efficiency. Since the HP supply-demand ratio
      is a critical bottleneck in these types of instances, we prioritize tasks that 
      maximize the utilization of high-HP tugboats while minimizing 'leftover' capacity.
    """
    
    current_sol = problem_state['current_solution']
    num_tasks = problem_state['num_tasks']
    num_tugs = problem_state['num_tugboats']
    
    # Identify unsolved tasks
    solved_tasks = set(current_sol.task_tugboats.keys())
    unsolved_tasks = [i + 1 for i in range(num_tasks) if (i + 1) not in solved_tasks]
    
    if not unsolved_tasks:
        return None, algorithm_data

    # 1. Sort tasks by a 'Tightness-to-Demand' ratio
    # High HP demand + Narrow Time Window = Priority
    def get_task_priority(tid):
        idx = tid - 1
        tw_width = max(0.5, problem_state['task_time_window_upper'][idx] - problem_state['task_time_window_lower'][idx])
        hp_demand = problem_state['task_min_horsepower'][idx]
        # We want small TW and large HP to have high priority
        return hp_demand / tw_width

    unsolved_tasks.sort(key=get_task_priority, reverse=True)

    # 2. Evaluate insertion for the top priority task
    target_task = unsolved_tasks[0]
    t_idx = target_task - 1
    min_hp_req = problem_state['task_min_horsepower'][t_idx]
    max_tugs_req = problem_state['task_max_tugs'][t_idx]
    a_s = problem_state['task_time_window_lower'][t_idx]
    b_s = problem_state['task_time_window_upper'][t_idx]
    d_s = problem_state['task_service_distance'][t_idx]

    # Pre-calculate service times for each speed level
    service_times = [d_s / v for v in problem_state['speed_values']]

    # 3. Find feasible tugboat combinations
    # We look for tugboats that are currently free around the time window
    potential_tugs = []
    for k in range(num_tugs):
        route = current_sol.routes[k]
        last_time = 0.0
        last_node = -1 # Depot 0
        
        if route:
            last_task = route[-1]
            last_speed = current_sol.task_service_speeds[last_task]
            last_time = current_sol.task_start_times[last_task] + (problem_state['task_service_distance'][last_task-1] / problem_state['speed_values'][last_speed])
            last_node = last_task
        
        potential_tugs.append({
            'id': k,
            'finish_time': last_time,
            'last_node': last_node,
            'hp': problem_state['tugboat_horsepower'][k]
        })

    # Try different service speeds (start with fast to maximize task completion)
    for s_speed in [2, 1, 0]:
        s_time = service_times[s_speed]
        
        # Filter tugboats that can reach the task within the time window
        reachable_tugs = []
        for tug in potential_tugs:
            dist_key = f"{tug['last_node']}_{target_task}" if tug['last_node'] != -1 else f"0_{target_task}"
            dist_to = problem_state['distance_matrix'].get(dist_key, 999.0)
            
            # Earliest arrival at fast transit speed
            min_transit_time = dist_to / problem_state['speed_values'][2]
            earliest_start = max(a_s, tug['finish_time'] + min_transit_time)
            
            if earliest_start <= b_s:
                reachable_tugs.append({
                    'id': tug['id'],
                    'earliest_start': earliest_start,
                    'dist_to': dist_to,
                    'hp': tug['hp']
                })
        
        # Sort reachable tugs by HP efficiency (descending)
        reachable_tugs.sort(key=lambda x: x['hp'], reverse=True)
        
        # Greedy combination to meet HP requirement
        selected_tugs = []
        current_hp = 0.0
        latest_arrival = a_s
        
        for rt in reachable_tugs:
            selected_tugs.append(rt['id'])
            current_hp += rt['hp']
            latest_arrival = max(latest_arrival, rt['earliest_start'])
            
            if current_hp >= min_hp_req and len(selected_tugs) <= max_tugs_req:
                # Potential match found
                # Verify transit speed level to hit the latest_arrival
                t_speeds_to = []
                for st_id in selected_tugs:
                    # Find tug info
                    tug_info = next(t for t in reachable_tugs if t['id'] == st_id)
                    # Select slowest possible transit speed that still meets latest_arrival to save fuel
                    chosen_v_to = 2
                    for v_lv in [0, 1, 2]:
                        needed = tug_info['dist_to'] / problem_state['speed_values'][v_lv]
                        # Find tug in potential_tugs for finish_time
                        tug_base = potential_tugs[st_id]
                        if tug_base['finish_time'] + needed <= latest_arrival:
                            chosen_v_to = v_lv
                            break
                    t_speeds_to.append(chosen_v_to)

                # Create the operator
                from .operators import AppendTaskOperator
                op = AppendTaskOperator(
                    tugboat_ids=selected_tugs,
                    task_id=target_task,
                    start_time=latest_arrival,
                    service_speed=s_speed,
                    transit_speeds_to=t_speeds_to,
                    transit_speeds_from=1 # Default medium
                )
                return op, algorithm_data
            
            if len(selected_tugs) >= max_tugs_req:
                break

    return None, algorithm_data
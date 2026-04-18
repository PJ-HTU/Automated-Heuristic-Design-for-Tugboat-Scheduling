import math
from typing import List, Dict, Union, Tuple

def collaborative_slack_aware_v9f4(problem_state: dict, algorithm_data: dict, **kwargs) -> tuple:
    """
    A robust greedy heuristic that prioritizes collaborative tasks while ensuring 
    strict feasibility for fuel, time windows, and base return constraints.
    """
    # 1. Extract problem data
    num_tasks = problem_state['num_tasks']
    num_tugboats = problem_state['num_tugboats']
    task_min_hp = problem_state['task_min_horsepower']
    task_max_tugs = problem_state['task_max_tugs']
    task_tw_lower = problem_state['task_time_window_lower']
    task_tw_upper = problem_state['task_time_window_upper']
    task_duration = problem_state['task_service_time']
    tug_hp = problem_state['tugboat_horsepower']
    tug_fuel_cap = problem_state['tugboat_fuel_capacity']
    tug_alpha = problem_state['tugboat_alpha']
    tug_beta = problem_state['tugboat_beta']
    tug_base_map = problem_state['tugboat_base_assignment']
    base_cap = problem_state['base_capacity']
    time_matrix = problem_state['time_matrix']
    planning_horizon = problem_state['planning_horizon']
    sol = problem_state['current_solution']
    
    # 2. Identify uncompleted tasks and sort by priority
    completed_tasks = set(sol.task_tugboats.keys())
    uncompleted_tasks = [i for i in range(1, num_tasks + 1) if i not in completed_tasks]
    
    if not uncompleted_tasks:
        return None, algorithm_data

    # Priority: High HP (Collaboration) -> Early Deadline -> Long Duration
    uncompleted_tasks.sort(key=lambda t: (-(task_min_hp[t-1]), task_tw_upper[t-1], -task_duration[t-1]))

    # 3. Track current state of tugboats (Time, Node, Fuel Consumed)
    tug_times = [0.0] * num_tugboats
    tug_nodes = [0] * num_tugboats
    tug_fuel_used = [0.0] * num_tugboats
    base_usage = {b: 0 for b in range(-1, -problem_state['num_bases'] - 1, -1)}
    
    for k in range(num_tugboats):
        home_base = tug_base_map[k]
        tug_nodes[k] = home_base
        route = sol.routes[k]
        
        if len(route) > 0:
            base_usage[home_base] += 1
            # Reconstruct state after last task
            for i, t_id in enumerate(route):
                prev_node = home_base if i == 0 else route[i-1]
                t_idx = t_id - 1
                start_t = sol.task_start_times[t_id]
                
                # Fuel: Travel to task + Service
                travel_key = f"{prev_node}_{t_id}"
                t_travel = time_matrix.get(travel_key, 0.0)
                tug_fuel_used[k] += t_travel * tug_beta[k] * tug_hp[k]
                tug_fuel_used[k] += task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
                
            last_task = route[-1]
            tug_nodes[k] = last_task
            tug_times[k] = sol.task_start_times[last_task] + task_duration[last_task-1]

    # 4. Greedy Selection with Strict Feasibility Look-ahead
    for task_id in uncompleted_tasks:
        t_idx = task_id - 1
        req_hp = task_min_hp[t_idx]
        max_v = task_max_tugs[t_idx]
        
        candidates = []
        for k in range(num_tugboats):
            home_base = tug_base_map[k]
            # Base capacity check for new departures
            if len(sol.routes[k]) == 0 and base_usage[home_base] >= base_cap[abs(home_base)-1]:
                continue
                
            # Time Feasibility
            travel_key = f"{tug_nodes[k]}_{task_id}"
            t_travel = time_matrix.get(travel_key, 1e6)
            arrival = tug_times[k] + t_travel
            earliest_start = max(arrival, task_tw_lower[t_idx])
            
            if earliest_start > task_tw_upper[t_idx] or earliest_start + task_duration[t_idx] > planning_horizon:
                continue
                
            # Fuel & Return-to-Base Feasibility Look-ahead
            # 1. Fuel for this leg
            fuel_to_task = t_travel * tug_beta[k] * tug_hp[k]
            fuel_service = task_duration[t_idx] * tug_alpha[k] * tug_hp[k]
            
            # 2. Fuel and Time to return home after this task
            dest_node = num_tasks + abs(home_base)
            return_key = f"{task_id}_{dest_node}"
            t_return = time_matrix.get(return_key, 1e6)
            fuel_return = t_return * tug_beta[k] * tug_hp[k]
            
            total_fuel_if_assigned = tug_fuel_used[k] + fuel_to_task + fuel_service + fuel_return
            total_time_if_assigned = earliest_start + task_duration[t_idx] + t_return
            
            if total_fuel_if_assigned <= tug_fuel_cap[k] and total_time_if_assigned <= planning_horizon:
                candidates.append({
                    'id': k,
                    'earliest': earliest_start,
                    'hp': tug_hp[k],
                    'slack': task_tw_upper[t_idx] - earliest_start
                })
        
        # Sort by earliest start and then by HP to satisfy requirement with fewer vessels
        candidates.sort(key=lambda x: (x['earliest'], -x['hp']))
        
        team = []
        current_hp = 0.0
        latest_start = 0.0
        for cand in candidates:
            team.append(cand['id'])
            current_hp += cand['hp']
            latest_start = max(latest_start, cand['earliest'])
            
            if current_hp >= req_hp:
                if len(team) <= max_v:
                    # Final check: Does the latest start time still work for everyone in the team?
                    # Since latest_start >= all cand['earliest'], we only check the upper bound.
                    if latest_start <= task_tw_upper[t_idx]:
                        return AppendTaskOperator(
                            tugboat_ids=team,
                            task_id=task_id,
                            start_time=latest_start
                        ), algorithm_data
                break
                
    return None, algorithm_data